"""Exact original G1 sample versus same categorical component without noise."""


def decode(head, z, rule):
    import torch
    if rule not in ('sample', 'component_center'):
        raise ValueError('only registered noise-removal contrast is supported')
    logits, means, logstd = head.distribution(z)
    index = torch.multinomial(logits.softmax(-1), 1).squeeze(-1)
    row = torch.arange(len(z), device=z.device)
    center = means[row, index]
    # Consume the same Gaussian draw in both policies to avoid changing the
    # subsequent categorical RNG stream merely by suppressing this noise.
    gaussian = torch.randn_like(center)
    noise = gaussian * logstd[row, index].exp()
    sampled = center + noise
    output = sampled if rule == 'sample' else center
    return output.reshape(-1, 6, 2), {'component': index, 'center': center,
        'noise': noise, 'logits': logits, 'logstd': logstd,
        'sampled': sampled, 'rule': rule}
