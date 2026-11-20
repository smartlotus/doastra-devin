"""CPU-only process fixture. This entry never imports the native worker."""
def execute(payload,directory):
    if payload.get('fail'):raise ValueError('Prospective process fixture failure')
    return dict(value=payload['value']+1,fixture_only=True,native_calls=0,model_loads=0,new_Y_labels=0)
