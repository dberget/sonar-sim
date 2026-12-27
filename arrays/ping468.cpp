// Single-band point echoes. Reuse propagation routines and phase lookup.
#include "element_echo.cpp"
extern "C" void ping(int begin, int end, int count, int bins, double fs,
                     double c, double omega, const double *f,
                     const double *elem, const double *points, Z *out) {
  for (int a = begin; a < end; a++) {
    Z *dst = out + a * bins;
    for (int j = 0; j < count; j++) {
      const double *q = points + j * 6;
      double lr = arrival(q[0], q[1], q[2], q[3], elem + 3 * a, omega, c);
      double tau = (q[3] + lr) / c, k = tau * fs;
      int ix = int(k);
      if (ix < 0 || ix + 1 >= bins)
        continue;
      float frac = k - ix;
      Z v = ph(-tau * f[0]) * Z(q[4], q[5]) * float(q[3] / lr);
      dst[ix] += v * (1 - frac);
      dst[ix + 1] += v * frac;
    }
  }
}
