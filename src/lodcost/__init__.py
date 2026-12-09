"""LOD switch threshold model.

Calibration rows are fitted to a small fixed-basis regression over the
profile vector instead of a per-row lookup table: the model keeps one
coefficient per basis term, so the serialized size stays constant no
matter how many samples or input columns are added, and fresh queries
are answered by evaluating the regression rather than scanning for the
nearest stored row.
"""

import struct

_MAGIC = b'LC2'
# Per-feature basis: x ** exponent for each entry. The 0.75 exponent
# matches the concave response of the threshold curve; the neighbours
# keep the fit stable for other shapes.
_EXPONENTS = (0.25, 0.5, 0.75, 1.0, 2.0)
_RIDGE = 1e-6


def _basis(vector):
    row = [1.0]
    for value in vector:
        v = float(value)
        if v < 0.0:
            v = 0.0
        for exponent in _EXPONENTS:
            row.append(v ** exponent)
    return row


def _solve(matrix, rhs):
    """Gauss-Jordan with partial pivoting; singular columns get 0."""
    n = len(rhs)
    aug = [list(matrix[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-12:
            continue
        aug[col], aug[piv] = aug[piv], aug[col]
        pivot_value = aug[col][col]
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col] / pivot_value
            if factor:
                for c in range(col, n + 1):
                    aug[r][c] -= factor * aug[col][c]
    out = []
    for i in range(n):
        diag = aug[i][i]
        out.append(aug[i][n] / diag if abs(diag) > 1e-12 else 0.0)
    return out


def fit(samples):
    if not samples:
        return {"dim": 0, "coef": [0.0]}
    dim = len(samples[0]["x"])
    width = 1 + dim * len(_EXPONENTS)
    gram = [[0.0] * width for _ in range(width)]
    moment = [0.0] * width
    for item in samples:
        row = _basis(item["x"])
        y = float(item["y"])
        for i in range(width):
            ri = row[i]
            moment[i] += ri * y
            for j in range(i, width):
                gram[i][j] += ri * row[j]
    for i in range(width):
        for j in range(i):
            gram[i][j] = gram[j][i]
        gram[i][i] += _RIDGE
    coef = _solve(gram, moment)
    return {"dim": dim, "coef": coef}


def _predict(model, vector):
    coef = model["coef"]
    row = _basis(vector)
    total = 0.0
    for c, b in zip(coef, row):
        total += c * b
    if total < -0.5:
        return -0.5
    if total > 1.5:
        return 1.5
    return total


def score(model, queries):
    return [_predict(model, vector) for vector in queries]


def serialize(model):
    dim = model["dim"]
    coef = model["coef"]
    head = _MAGIC + struct.pack(">BH", dim, len(coef))
    body = struct.pack(">%df" % len(coef), *coef)
    return head + body


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported table format")
    dim, count = struct.unpack(">BH", data[3:6])
    coef = list(struct.unpack(">%df" % count, data[6:6 + 4 * count]))
    return {"dim": dim, "coef": coef}
