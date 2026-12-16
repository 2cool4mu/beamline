"""Bessel functions

Needed mainly for the RF cavities

Unfortunately, JAX does not have built-in Bessel functions, other than
jax.scipy.special.bessel_jn, which has limited functionality.

A PR exists https://github.com/jax-ml/jax/pull/17038 to add Bessel functions to JAX, but it has not yet been merged.
Here we take the example implementation from that PR and adapt it

A cosine-based series expansion can be found in https://arxiv.org/pdf/2206.05334
It is good for small x
"""

from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
from jax.scipy.special import gamma

from beamline.jax.types import SFloat, SInt

RP1 = jnp.array(
    [
        -8.99971225705559398224e8,
        4.52228297998194034323e11,
        -7.27494245221818276015e13,
        3.68295732863852883286e15,
    ]
)
RQ1 = jnp.array(
    [
        1.0,
        6.20836478118054335476e2,
        2.56987256757748830383e5,
        8.35146791431949253037e7,
        2.21511595479792499675e10,
        4.74914122079991414898e12,
        7.84369607876235854894e14,
        8.95222336184627338078e16,
        5.32278620332680085395e18,
    ]
)

PP1 = jnp.array(
    [
        7.62125616208173112003e-4,
        7.31397056940917570436e-2,
        1.12719608129684925192e0,
        5.11207951146807644818e0,
        8.42404590141772420927e0,
        5.21451598682361504063e0,
        1.00000000000000000254e0,
    ]
)
PQ1 = jnp.array(
    [
        5.71323128072548699714e-4,
        6.88455908754495404082e-2,
        1.10514232634061696926e0,
        5.07386386128601488557e0,
        8.39985554327604159757e0,
        5.20982848682361821619e0,
        9.99999999999999997461e-1,
    ]
)

QP1 = jnp.array(
    [
        5.10862594750176621635e-2,
        4.98213872951233449420e0,
        7.58238284132545283818e1,
        3.66779609360150777800e2,
        7.10856304998926107277e2,
        5.97489612400613639965e2,
        2.11688757100572135698e2,
        2.52070205858023719784e1,
    ]
)
QQ1 = jnp.array(
    [
        1.0,
        7.42373277035675149943e1,
        1.05644886038262816351e3,
        4.98641058337653607651e3,
        9.56231892404756170795e3,
        7.99704160447350683650e3,
        2.82619278517639096600e3,
        3.36093607810698293419e2,
    ]
)

YP1 = jnp.array(
    [
        1.26320474790178026440e9,
        -6.47355876379160291031e11,
        1.14509511541823727583e14,
        -8.12770255501325109621e15,
        2.02439475713594898196e17,
        -7.78877196265950026825e17,
    ]
)
YQ1 = jnp.array(
    [
        5.94301592346128195359e2,
        2.35564092943068577943e5,
        7.34811944459721705660e7,
        1.87601316108706159478e10,
        3.88231277496238566008e12,
        6.20557727146953693363e14,
        6.87141087355300489866e16,
        3.97270608116560655612e18,
    ]
)

Z1 = 1.46819706421238932572e1
Z2 = 4.92184563216946036703e1


def _j1_small(x: SFloat) -> SFloat:
    """Implementation of J1 for x < 5"""
    z = x * x
    w = jnp.polyval(RP1, z) / jnp.polyval(RQ1, z)
    w = w * x * (z - Z1) * (z - Z2)
    return w


def _j1_large_c(x: SFloat) -> SFloat:
    w = 5.0 / x
    z = w * w
    p = jnp.polyval(PP1, z) / jnp.polyval(PQ1, z)
    q = jnp.polyval(QP1, z) / jnp.polyval(QQ1, z)
    xn = x - 3 * jnp.pi / 4
    p = p * jnp.cos(xn) - w * q * jnp.sin(xn)
    return p * jnp.sqrt(2 / jnp.pi) / jnp.sqrt(x)


def _j1(x: SFloat) -> SFloat:
    x0 = jax.lax.select(x == 0.0, 1e-10, x)
    return jax.lax.select(
        x == 0.0,
        jnp.zeros_like(x),
        jax.lax.select(
            x < 5.0,
            _j1_small(x0),
            _j1_large_c(x0),
        ),
    )


PP0 = jnp.array(
    [
        7.96936729297347051624e-4,
        8.28352392107440799803e-2,
        1.23953371646414299388e0,
        5.44725003058768775090e0,
        8.74716500199817011941e0,
        5.30324038235394892183e0,
        9.99999999999999997821e-1,
    ]
)
PQ0 = jnp.array(
    [
        9.24408810558863637013e-4,
        8.56288474354474431428e-2,
        1.25352743901058953537e0,
        5.47097740330417105182e0,
        8.76190883237069594232e0,
        5.30605288235394617618e0,
        1.00000000000000000218e0,
    ]
)

QP0 = jnp.array(
    [
        -1.13663838898469149931e-2,
        -1.28252718670509318512e0,
        -1.95539544257735972385e1,
        -9.32060152123768231369e1,
        -1.77681167980488050595e2,
        -1.47077505154951170175e2,
        -5.14105326766599330220e1,
        -6.05014350600728481186e0,
    ]
)
QQ0 = jnp.array(
    [
        1.0,
        6.43178256118178023184e1,
        8.56430025976980587198e2,
        3.88240183605401609683e3,
        7.24046774195652478189e3,
        5.93072701187316984827e3,
        2.06209331660327847417e3,
        2.42005740240291393179e2,
    ]
)

YP0 = jnp.array(
    [
        1.55924367855235737965e4,
        -1.46639295903971606143e7,
        5.43526477051876500413e9,
        -9.82136065717911466409e11,
        8.75906394395366999549e13,
        -3.46628303384729719441e15,
        4.42733268572569800351e16,
        -1.84950800436986690637e16,
    ]
)
YQ0 = jnp.array(
    [
        1.04128353664259848412e3,
        6.26107330137134956842e5,
        2.68919633393814121987e8,
        8.64002487103935000337e10,
        2.02979612750105546709e13,
        3.17157752842975028269e15,
        2.50596256172653059228e17,
    ]
)

DR10 = 5.78318596294678452118e0
DR20 = 3.04712623436620863991e1

RP0 = jnp.array(
    [
        -4.79443220978201773821e9,
        1.95617491946556577543e12,
        -2.49248344360967716204e14,
        9.70862251047306323952e15,
    ]
)
RQ0 = jnp.array(
    [
        1.0,
        4.99563147152651017219e2,
        1.73785401676374683123e5,
        4.84409658339962045305e7,
        1.11855537045356834862e10,
        2.11277520115489217587e12,
        3.10518229857422583814e14,
        3.18121955943204943306e16,
        1.71086294081043136091e18,
    ]
)


def _j0_small(x: SFloat) -> SFloat:
    """
    Implementation of J0 for x < 5
    """
    z = x * x
    p = (z - DR10) * (z - DR20)
    p = p * jnp.polyval(RP0, z) / jnp.polyval(RQ0, z)
    return jnp.where(x < 1e-5, 1 - z / 4.0, p)


def _j0_large(x: SFloat) -> SFloat:
    """
    Implementation of J0 for x >= 5
    """
    w = 5.0 / x
    q = 25.0 / (x * x)
    p = jnp.polyval(PP0, q) / jnp.polyval(PQ0, q)
    q = jnp.polyval(QP0, q) / jnp.polyval(QQ0, q)
    xn = x - jnp.pi / 4
    p = p * jnp.cos(xn) - w * q * jnp.sin(xn)
    return p * jnp.sqrt(2 / jnp.pi) / jnp.sqrt(x)


def _j0(x: SFloat) -> SFloat:
    x0 = jax.lax.select(x == 0.0, 1e-10, x)
    return jax.lax.select(
        x == 0.0,
        jnp.ones_like(x),
        jax.lax.select(
            x < 5.0,
            _j0_small(x0),
            _j0_large(x0),
        ),
    )


_FwdState = tuple[SFloat, SFloat, SInt]
"""J_{v-1}, J_v, v"""


def _jv_forward_recurrence(v: SInt, x: SFloat) -> SFloat:
    def cond(state: _FwdState):
        _, _, n = state
        return n < jnp.abs(v)

    def body(state: _FwdState) -> _FwdState:
        jnm1, jn, n = state
        term = (2 * n) / x * jn
        jnplus = term - jnm1
        return jn, jnplus, n + 1

    _, jn, _ = jax.lax.while_loop(cond, body, (_j0(x), _j1(x), jnp.ones_like(v)))
    return jn


_BwdState = tuple[SFloat, SFloat, SInt, SFloat]
"""J_n, J_{n+1}, n, J_v"""


def _jv_backward_recurrence(v: SInt, x: SFloat) -> SFloat:
    """Use Miller's algorithm to compute for x < 1"""

    def cond(state: _BwdState):
        _, _, n, _ = state
        return n > 0

    def body(state: _BwdState) -> _BwdState:
        jn, jnp1, n, out = state
        out = jnp.where(n == v, jn, out)
        term = (2 * n) / x * jn
        jnminus = term - jnp1
        return jnminus, jn, n - 1, out

    start = (
        jnp.full_like(x, 0.1),
        jnp.zeros_like(x),
        v + jnp.ceil(jnp.sqrt(jnp.abs(v)) + 4).astype(int),
        jnp.zeros_like(x),
    )
    j0, _, _, out = jax.lax.while_loop(cond, body, start)

    # normalize
    scale = _j0(x) / j0
    jn = out * scale
    return jn


def _jv_small_asymptotic(v: SInt, x: SFloat) -> SFloat:
    """Asymptotic expansion for small x

    The backward recurrence seems to do a good job already, so this is unused.
    """

    def body(n: int, acc: SFloat) -> SFloat:
        numer = jnp.power(-1.0, n) * jnp.power(x / 2, 2 * n + v)
        denom = gamma(n + 1) * gamma(v + n + 1)
        return acc + numer / denom

    return jax.lax.fori_loop(0, 7, body, jnp.zeros_like(x))


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _jv_traced(v: SInt, x: SFloat) -> SFloat:
    """J_v(x) for an order that may be traced: every branch is evaluated

    Uses recurrence relations to compute J_v from J_0 and J_1.
    This does not yet handle orders other than integers.

    Args:
        v: Order of the Bessel function (integer)
        x: Real valued input

    Returns:
        J_v(x) values
    """
    v, x = jnp.broadcast_arrays(v, x)

    # reflect v if negative
    vfact = jnp.where(v < 0, jnp.pow(-1.0, v), 1.0)
    v = jnp.abs(v)

    # reflect x if negative
    xfact = jnp.where(x < 0, jnp.pow(-1.0, v), 1.0)
    x = jnp.abs(x)
    x0 = jax.lax.select(x == 0.0, 1e-10, x)

    return (
        vfact
        * xfact
        * jax.lax.select(
            v == 0,
            _j0(x),
            jax.lax.select(
                v == 1,
                _j1(x),
                jax.lax.select(
                    x == 0.0,
                    x,
                    jax.lax.select(
                        x < 1.0,
                        _jv_backward_recurrence(v, x0),
                        _jv_forward_recurrence(v, x0),
                    ),
                ),
            ),
        )
    )


@_jv_traced.defjvp
def _jv_jvp_fwd(v: SInt, primals, tangents):
    (x,) = primals
    (dx,) = tangents
    y = _jv_traced(v, x)
    dydx = (_jv_traced(v - 1, x) - _jv_traced(v + 1, x)) / 2
    return y, dx * dydx


def _j1_over_x(x: SFloat, j1: SFloat) -> SFloat:
    """J_1(x) / x from J_1(x): its Taylor series in x^2 below |x| = 0.1, where
    the quotient (and its derivatives) would cancel"""
    x2 = x * x
    small = x2 < _SMALL_X2
    q = x2 / 4
    series = (1 - q / 2 * (1 - q / 6 * (1 - q / 12 * (1 - q / 20)))) / 2
    return jnp.where(small, series, j1 / jnp.where(small, 1.0, x))


@jax.custom_jvp
def j0(x: SFloat) -> SFloat:
    """J_0(x), with J_0' = -J_1 as its derivative rule"""
    return _j0(jnp.abs(x))


@j0.defjvp
def _j0_jvp(primals, tangents):
    (x,), (dx,) = primals, tangents
    return j0(x), -j1(x) * dx


@jax.custom_jvp
def j1(x: SFloat) -> SFloat:
    """J_1(x), with J_1' = J_0 - J_1 / x as its derivative rule"""
    return jnp.sign(x) * _j1(jnp.abs(x))


@j1.defjvp
def _j1_jvp(primals, tangents):
    (x,), (dx,) = primals, tangents
    y = j1(x)
    return y, (j0(x) - _j1_over_x(x, y)) * dx


_SERIES_TERMS = 25
"""Terms of the power series used below x = v + 2 (x < 12 for v <= 10)"""


def _jn_series(n: int, x: SFloat) -> SFloat:
    """J_n(x) = sum_k (-x^2/4)^k (x/2)^n / (k! (n + k)!), static n >= 0"""
    q = -(x * x) / 4
    term = (x / 2) ** n / math.factorial(n)
    total = term
    for k in range(1, _SERIES_TERMS):
        term = term * q / (k * (n + k))
        total = total + term
    return total


def _jn_triple(v: int, x: SFloat) -> tuple[SFloat, SFloat, SFloat]:
    """J_{v-1}, J_v, J_{v+1} at x >= 0 for a static order v >= 1, loops unrolled

    The power series below x = v + 2, where forward recurrence is unstable (it
    is only stable for x above the order); forward recurrence from J_0, J_1 above.
    """
    series = x < v + 2
    # keep each unused branch finite (and its gradient)
    xs = jnp.where(series, x, 0.0)
    xf = jnp.where(series, v + 2.0, x)
    a, b = _j0(xf), _j1(xf)
    fwd = [a, b]
    for n in range(1, v + 1):
        a, b = b, 2 * n / xf * b - a
        fwd.append(b)
    out = [jnp.where(series, _jn_series(k, xs), fwd[k]) for k in (v - 1, v, v + 1)]
    return out[0], out[1], out[2]


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _jn_static(v: int, x: SFloat) -> SFloat:
    """J_v(x) for a static integer order v >= 2"""
    xfact = (-1.0) ** v
    return jnp.where(x < 0, xfact, 1.0) * _jn_triple(v, jnp.abs(x))[1]


@_jn_static.defjvp
def _jn_static_jvp(v: int, primals, tangents):
    (x,), (dx,) = primals, tangents
    jm, j, jp = _jn_triple(v, jnp.abs(x))
    # J_v(-x) = (-1)^v J_v(x), so the derivative has the opposite parity
    neg = x < 0
    y = jnp.where(neg, (-1.0) ** v, 1.0) * j
    dy = jnp.where(neg, (-1.0) ** (v + 1), 1.0) * (jm - jp) / 2
    return y, dy * dx


def jv(v: int | SInt, x: SFloat) -> SFloat:
    """Compute the Bessel function J_v(x) of integer order

    A Python int order is dispatched statically: :func:`j0` and :func:`j1`
    directly, otherwise unrolled recurrences that also give the derivative.
    A traced order evaluates every branch, with while loops.

    Args:
        v: Order of the Bessel function (integer)
        x: Real valued input

    Returns:
        J_v(x) values
    """
    if isinstance(v, int):
        sign = (-1.0) ** v if v < 0 else 1.0
        n = abs(v)
        if n == 0:
            return j0(x)
        if n == 1:
            return sign * j1(x)
        return sign * _jn_static(n, x)
    return _jv_traced(v, x)


_SMALL_X2 = 1e-2
"""x^2 below which j0_j1x uses its Taylor series (x < 0.1)"""


def j0_j1x(x2: SFloat) -> tuple[SFloat, SFloat]:
    """J_0(x) and J_1(x) / x as smooth functions of x^2

    Both are even in x, and computing them from x = sqrt(x^2) is singular in
    derivatives at x = 0. Below x = 0.1 use their Taylor series in q = x^2 / 4
    (truncated after q^4, error < 1e-17), and jv otherwise.

    Args:
        x2: Square of the (real) argument, x2 >= 0

    Returns:
        (J_0(x), J_1(x) / x)
    """
    small = x2 < _SMALL_X2
    q = x2 / 4
    j0_series = 1 - q * (1 - q / 4 * (1 - q / 9 * (1 - q / 16)))
    j1x_series = (1 - q / 2 * (1 - q / 6 * (1 - q / 12 * (1 - q / 20)))) / 2
    # double-where: keep the jv branch (and its gradient) away from x = 0
    x = jnp.sqrt(jnp.where(small, _SMALL_X2, x2))
    j0x = j0(x)
    j1x = j1(x) / x
    return jnp.where(small, j0_series, j0x), jnp.where(small, j1x_series, j1x)
