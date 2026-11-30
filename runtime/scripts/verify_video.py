"""Decode every video frame and match its multiplexed PTS and source index to the captured episode."""
import argparse
import json
from pathlib import Path
import subprocess
import re
import imageio_ffmpeg
from fractions import Fraction
import numpy as np


def inspect(episode, video):
    side = json.loads(video.with_suffix('.render.json').read_text())
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-nostdin', '-nostats', '-xerror',
               '-i', str(video), '-map', '0:v:0', '-vf', 'showinfo=checksum=0', '-f', 'null', '-']
    # Use integer packet timestamps and the decoder's rational time base.
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    config = re.search(r'config in time_base: (\d+/\d+), frame_rate: (\d+/\d+)', result.stderr)
    rows = re.findall(r'\bn:\s*(\d+) pts:\s*(-?\d+).*?\bs:(\d+)x(\d+)', result.stderr)
    if config is None or not rows:
        raise ValueError('FFmpeg returned no decoded video frames')
    timestamps = np.array([int(row[1]) for row in rows], dtype=np.int64)
    times = timestamps * float(Fraction(config[1]))
    rate = float(Fraction(config[2]))
    width, height = map(int, rows[0][2:])
    if any(int(row[0]) != index or row[2:] != rows[0][2:] for index, row in enumerate(rows)):
        raise ValueError('Frame ordering or dimensions changed during decoding')
    with np.load(episode, allow_pickle=False) as data:
        steps = data['step']
        if 'source_frame_indices' in side:
            indices = np.array(side['source_frame_indices'],dtype=int)
        else:
            indices = np.searchsorted(steps, side['source_steps'])
        selected_steps = steps[indices]
        recorded_steps = np.asarray(side.get('source_steps', selected_steps))
        expected_fps = float(side['fps'])
        checks = dict(renderer=side['success'] is True, frame_count=len(times)==side['frames']==len(indices),
            ordered=bool(np.all(np.diff(indices)>0)), source_steps=bool(np.array_equal(recorded_steps,selected_steps)),
            fps=abs(rate-expected_fps) < max(1e-4, expected_fps*1e-4),
            pts=bool(np.allclose(times-times[0],np.arange(len(times))/rate,atol=1e-3)),
            joints=bool(np.isfinite(data['joint_pos'][indices]).all()))
        pose_key = 'banana_gel_pose_xyzw' if str(data['task']) == 'banana_mpm_franka' else 'ee_pose_wxyz'
        checks[pose_key + '_finite'] = bool(np.isfinite(data[pose_key][indices]).all())
        speed = float(side.get('render_profile', {}).get('video', {}).get('speed', 1.0))
        source_time = (selected_steps-selected_steps[0]) * float(data['dt']) / speed
        sampling_offset = (times-times[0])-source_time
        return dict(passed=all(checks.values()),checks=checks,frames=len(times),size=[width,height],
            max_nominal_pts_offset_from_source_s=float(np.abs(sampling_offset).max()),
            fps=rate,first_source_step=int(selected_steps[0]),last_source_step=int(selected_steps[-1]),
            first_source_s=float(selected_steps[0]*data['dt']),last_source_s=float(selected_steps[-1]*data['dt']),
            max_joint_replay_error=side.get('max_joint_error'),max_actor_replay_error=side.get('max_actor_error'),
            max_node_replay_error=side.get('max_node_error'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('episode', type=Path);p.add_argument('video',type=Path)
    a=p.parse_args();report=inspect(a.episode,a.video);print(json.dumps(report,indent=2));raise SystemExit(0 if report['passed'] else 1)
