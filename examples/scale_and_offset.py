"""Run:  synbit run examples/scale_and_offset.py 1.5,2,-3.25 2 0.5
One thread per element: out[t] = a[t] * scale + offset."""


def k(t: index, a: f32s, scale: f32, offset: f32) -> f32:
    return a[t] * scale + offset
