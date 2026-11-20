def physical_reset_sha(env):
    """Exact original retained-P1 / AB-B full reset-vector namespace."""
    fields = ('qpos', 'qvel', 'act', 'ctrl', 'mocap_pos', 'mocap_quat', 'qacc_warmstart')
    values = {name: np.asarray(getattr(env.data, name)) for name in fields}
    values.update(time=np.asarray(env.data.time, dtype=np.float64),
                  target_body_position=env.model.body_pos[env.sign_body],
                  wrapper_step=np.asarray(env.current_step, dtype=np.int64))
    hasher = hashlib.sha256()
    for key, value in sorted(values.items()):
        for field in (key, str(value.dtype), repr(value.shape)):
            hasher.update(field.encode())
        hasher.update(np.ascontiguousarray(value).tobytes())
    return hasher.hexdigest()
