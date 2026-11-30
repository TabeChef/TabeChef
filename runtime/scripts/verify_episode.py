"""Check a recorded episode using synchronized arrays and the task's own acceptance criteria."""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np


def array_shape(archive, key):
    with archive.open(key + '.npy') as stream:
        version = np.lib.format.read_magic(stream)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _, dtype = reader(stream)
        if dtype.hasobject:
            raise ValueError(f'Object array in {key}')
        return shape


def verify(path):
    report = json.loads(path.with_suffix('.json').read_text())
    meta = report['metadata']
    task = report['task']
    checks = {'collector': report['success'] is True}
    details = {}
    with np.load(path, allow_pickle=False) as data, zipfile.ZipFile(path) as disk:
        steps = data['step']
        phases = data['phase']
        checks['monotonic_samples'] = len(steps) > 1 and bool((np.diff(steps) > 0).all())
        # The canonical banana recorder logs both measured gel frames in XYZW.
        pose_key = 'banana_gel_pose_xyzw' if task == 'banana_mpm_franka' else 'ee_pose_wxyz'
        if task == 'banana_mpm_franka':
            checks['two_measured_gel_frames'] = array_shape(disk, pose_key) == (len(steps), 2, 7)
        for key in ('phase', 'joint_pos', pose_key, 'actor_pose_wxyz', 'rgb', 'depth_mm', 'force'):
            shape = array_shape(disk, key)
            checks[key + '_aligned'] = shape[0] == len(steps) and (key not in ('rgb','depth_mm','force') or shape[1] == 2)
        for key in ('joint_pos', pose_key, 'actor_pose_wxyz'):
            checks[key + '_finite'] = bool(np.isfinite(data[key]).all())
        details.update(samples=len(steps), first_step=int(steps[0]), last_step=int(steps[-1]), phases=list(dict.fromkeys(phases.tolist())))
        if task == 'pour_tea':
            checks['physics_steps_match'] = np.array_equal(steps, data['replay_step'])
            checks['particle_and_body_states'] = all(array_shape(disk, k)[0] == len(steps) for k in ('replay_particles', 'replay_body_q'))
            checks['metered_volume'] = abs(meta['final_receiver_ml']-meta['serving_target_ml']) <= meta['accepted_volume_error_ml']
            checks['table_spill'] = meta['final_near_table_ml'] <= meta['accepted_near_table_ml']
            outlet = meta['outlet']
            checks['outlet_crossing'] = outlet['captured_particles'] == outlet['captured_with_observed_mouth_crossing'] > 0
            details.update({k:meta[k] for k in ('final_receiver_ml','serving_target_ml','final_near_table_ml','outlet')})
        elif task == 'scoop_soup':
            expected = [section['phase'] for section in meta['timeline']['sections']]
            checks['assembled_phases'] = details['phases'] == expected and expected in (['open','reset','pickup','stir','serve','place'], ['open','pickup','stir','serve','place'])
            checks['assembly_collision_check'] = not any(meta['timeline']['collision_candidate_frames'].values())
            checks['fresh_bilateral_tactile'] = meta['tactile']['bilateral_indentation_samples'] > 0
            details['execution_scope'] = report['execution_scope']
            stage_reports = [path.parent / name / 'report.json' for name in ('open_lid','stir','serve')]
            if any(p.exists() for p in stage_reports):
                opened, stir, served = [json.loads(p.read_text()) for p in stage_reports]
                checks['passive_lid'] = opened['passed'] and opened['unassisted_contact_free_frames'] == opened['unassisted_frames'] > 0
                checks['stirring'] = stir['particles'] > 0 and stir['cycles'] == 2 and stir['stir_peak_p95_particle_xy_travel_m'] > 0 and stir['peak_tunneled_particles'] == 0
                checks['serving'] = served['passed'] and served['mass_balance_error_ml'] < 1e-6
                details.update(lid_final_deg=opened['final_deg'], stirring_particles=stir['particles'], bowl_ml=served['bowl_ml'], spilled_ml=served['spilled_ml'])
        elif task == 'open_box':
            checks['passive_hinge'] = meta['passive_hinge'] and not meta['attachment']
            checks['opened'] = report['final_open_deg'] >= meta['target_open_deg']
            if meta['contacts'][-1]:
                checks['grasp'] = bool(meta.get('grasp_verified'))
            details.update(final_open_deg=report['final_open_deg'], target_open_deg=meta['target_open_deg'])
        elif task == 'clean_bowl':
            checks['wiped_all'] = meta['cleaned'] == meta['total'] > 0 and max(meta['spot_attempts']) <= 2
            checks['sponge_contact'] = meta['bowl_particle_contacts'] > 0 and meta['min_volume_ratio'] > 0 and meta['max_grasp_slip_m'] < .015
            checks['wipe_events'] = 0 < len(meta['contact_events']) <= 3
            details.update({k:meta[k] for k in ('cleaned','total','spot_attempts','max_grasp_slip_m','min_volume_ratio')})
        elif task == 'gentle_grasp':
            guard = meta['solver_force_guard']
            metrics = meta['final_metrics']
            checks['full_hold'] = meta['hold_time_s'] >= 2 - 1e-8 and metrics['bilateral_contact'] and metrics['lift_m'] >= .05 and metrics['compression_ratio'] <= .2
            checks['solver_force_guard'] = guard['enforced'] and guard['exceedance'] is None and max(guard['peak_n']) <= guard['limit_n']
            details.update(peak_n=guard['peak_n'], hold_s=meta['hold_time_s'], lift_m=metrics['lift_m'], compression_ratio=metrics['compression_ratio'], yaw_deg=meta['collection_sample']['yaw_deg'])
            valid = data['proxy_pad_force_valid']
            forces = data['proxy_pad_force_n']
            checks['sampled_reaction'] = bool(valid[1:].all() and np.isfinite(forces[valid]).all() and (not valid[0] or np.isfinite(forces[0]).all()))
            hold = np.flatnonzero(phases == 'hold')
            # A sampled step labels the post-step state. Count the span after the last lift sample.
            if len(hold):
                dt = float(data['dt'])
                previous = max(0, int(hold[0])-1)
                details['hold_phase_sampled_span_s'] = float((steps[hold[-1]]-steps[previous])*dt)
                checks['hold_phase'] = bool(len(hold)>1 and np.all(np.diff(hold)==1) and details['hold_phase_sampled_span_s'] + dt >= 2.)
            else:
                checks['hold_phase'] = False
            indices = np.flatnonzero(phases == 'close')
            if len(indices):
                from scipy.spatial.transform import Rotation
                q = data['ee_pose_wxyz'][indices[-1],3:]
                jaw_axis = Rotation.from_quat(q[[1,2,3,0]]).apply([0.,1.,0.])
                details['measured_close_ee_wxyz'] = q.tolist()
                details['measured_jaw_heading_deg'] = float(np.rad2deg(np.arctan2(jaw_axis[1], jaw_axis[0])))
        elif task == 'banana_mpm_franka':
            from importlib.util import spec_from_file_location, module_from_spec
            verifier = Path(__file__).with_name('verify_banana_mpm_serve.py')
            spec = spec_from_file_location('banana_checks', verifier)
            module = module_from_spec(spec)
            spec.loader.exec_module(module)
            physics = module.inspect(path)
            checks.update(physics['checks'])
            details['groups'] = physics['groups']
        else:
            raise ValueError('Unknown task: ' + task)
    return dict(task=task, passed=all(checks.values()), checks=checks, measurements=details)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    args = parser.parse_args()
    result = verify(args.episode)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)
