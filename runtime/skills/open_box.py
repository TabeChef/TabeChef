"""Open a hinged lid along link-bound contact targets."""


def open_hinged_box(task, articulation, contact, turn, grasp, *, target_open_deg,
                    handoff_open_deg=6.5, follow_contact=False, initial_open_fraction=1.0):
    """Shared open_box sequence using link-bound gel targets and real contact."""
    from envs.utils.skill import contact_probe

    lid = articulation.links["lid"]
    if any(target.actor is not lid for target in (contact, turn, grasp) if target is not None):
        raise ValueError("Opening contacts must bind to the lid link")

    def opened():
        return articulation.angle_deg() >= (handoff_open_deg if grasp or follow_contact else target_open_deg)

    def probe_contact(travel, tag):
        if contact.properties.get("probe_axis") == "inward_normal":
            return contact_probe(
                task, -task.contact_frame.sensor_pose(contact.sensor_side).R[:, 2],
                max_travel_m=travel, sensor_side=contact.sensor_side,
                depth_threshold_mm=contact.properties.get("probe_depth_mm", .6),
                stable_steps=12, settle_steps=180, allow_reached=True, tag=tag,
            )
        return task.atom.probe_local_z(travel, tag)

    if not task.move(task.atom.open_gripper(initial_open_fraction, gripper_steps=180), tag="open"):
        return False
    task.delay(1)
    if not task.move(task.atom.approach(contact, tag="precontact")):
        return False
    if not task.move(task.atom.move_to_pose(contact, control="contact", require_contact=True), tag="contact"):
        return False
    if not task.move(probe_contact(contact.properties.get("confirm_travel_m", .001), "confirm")):
        return False
    if not task.move(task.atom.move_to_pose(turn, control="contact", clear_opposite=True),
                     tag="turn", until=opened):
        return False
    if not opened():
        if not task.move(probe_contact(0.012, "insert")):
            return False
        if not opened() and not task.move(task.atom.lift(0.025, tag="lift", until=opened)):
            return False
    task.metadata["opened_deg"] = articulation.angle_deg()
    if follow_contact:
        if not task.move(task.contact_frame.follow_joint(
            articulation, "lid", target_open_deg, tag="open_lid",
            control_depth_mm=turn.properties.get("support_depth_mm", .3),
            angle_lead_deg=turn.properties.get("hinge_lead_deg"),
            timeout_s=turn.properties.get("hinge_timeout_s"))):
            return False
    elif grasp:
        if not task.move(task.atom.regrasp(grasp)):
            return False
        task.metadata.update(grasp_contact_name=grasp.properties.get("name"), grasp_verified=True)
        if not task.move(task.atom.follow_joint(articulation, "lid", target_open_deg, tag="open_lid")):
            return False
    return articulation.angle_deg() >= target_open_deg
