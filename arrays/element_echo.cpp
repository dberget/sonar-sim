// Complex baseband echo accumulation and spherical receive focusing.
// Units are metres, seconds and radians. Python partitions disjoint output
// rows.
#include <array>
#include <cmath>
#include <complex>
using Z = std::complex<float>;
constexpr double pi = 3.141592653589793;
constexpr int LUT = 32768, B = 5, NE = 156;
static const auto lut = []() {
  std::array<Z, LUT> a;
  for (int k = 0; k < LUT; ++k)
    a[k] = Z(cos(2 * pi * k / LUT), sin(2 * pi * k / LUT));
  return a;
}();
inline Z ph(double cycles) {
  return lut[long(std::nearbyint(cycles * LUT)) & (LUT - 1)];
}
inline double sq(double x) { return x * x; }
inline double distance(double x, double y, double z, const double *e) {
  return sqrt(sq(x - e[0]) + sq(y - e[1]) + sq(z - e[2]));
}
inline double arrival(double x, double y, double z, double r, const double *e,
                      double omega, double c) {
  double lr = distance(x, y, z, e);
  if (omega == 0)
    return lr;
  // Refine receiver position to the element-specific return time.
  for (int j = 0; j < 2; j++) {
    double da = omega * (lr - r) / c;
    double co = 1 - .5 * da * da;
    lr = distance(x * co - y * da, y * co + x * da, z, e);
  }
  return lr;
}
extern "C" void collect(int begin, int end, int count, int bins, double fs,
                        double c, double omega, const double *f,
                        const double *elem, const double *points, Z *out) {
  for (int a = begin; a < end; a++) {
    const double *e = elem + 3 * a;
    Z *dst = out + a * bins * B;
    for (int j = 0; j < count; j++) {
      // Coordinates pre-rotated to the central return time for this scatterer.
      const double *q = points + j * (4 + B);
      double lr = arrival(q[0], q[1], q[2], q[3], e, omega, c);
      double tau = (q[3] + lr) / c, k = tau * fs;
      int ix = int(k);
      if (ix < 0 || ix + 1 >= bins)
        continue;
      float frac = k - ix;
      for (int b = 0; b < B; b++) {
        Z v = ph(-tau * f[b]) * float(q[4 + b] * q[3] / lr);
        dst[ix * B + b] += v * (1 - frac);
        dst[(ix + 1) * B + b] += v * frac;
      }
    }
  }
}
extern "C" void focus(int begin, int end, int nr, int bins, double fs, double c,
                      double omega, const double *f, const double *elem,
                      const Z *data, const double *angles, const double *ranges,
                      const double *weights, float *power) {
  for (int i = begin; i < end; i++) {
    double sn = sin(angles[i]), cs = cos(angles[i]);
    for (int j = 0; j < nr; j++) {
      double r = ranges[j], yaw = omega * r / c;
      if (r * sn > 7.9 || r * cs < -3.4) {
        continue;
      }
      // Look halfway between transmit and receive headings.
      double x = -r * cs * sin(yaw), y = r * cs * cos(yaw), z = r * sn;

      Z sum[B] = {};
      for (int a = 0; a < 3 * NE; a++) {
        const double *e = elem + 3 * a;
        double lr = arrival(x, y, z, r, e, omega, c);
        double tau = (r + lr) / c, k = tau * fs;
        int ix = int(k);
        if (ix < 0 || ix + 1 >= bins)
          continue;
        float frac = k - ix;
        const Z *d = data + (a * bins + ix) * B;
        for (int b = 0; b < B; b++)
          sum[b] += float(weights[a]) * ph(tau * f[b]) *
                    (d[b] * (1 - frac) + d[B + b] * frac);
      }
      for (int b = 0; b < B; b++)
        power[(i * nr + j) * B + b] = std::norm(sum[b] / float(3 * NE));
    }
  }
}
