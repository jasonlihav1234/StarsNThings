#include "sky.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace
{

  // Approximate star color from the B-V color index (blue is negative).
  glm::vec3 colorFromBV(float bv)
  {
    const glm::vec3 blue{0.50f, 0.65f, 1.00f};
    const glm::vec3 white{1.00f, 0.96f, 0.92f};
    const glm::vec3 orange{1.00f, 0.52f, 0.22f};

    if (bv < 0.4f)
    {
      return glm::mix(blue, white, std::clamp((bv + 0.3f) / 0.7f, 0.0f, 1.0f));
    }
    return glm::mix(white, orange, std::clamp((bv - 0.4f) / 1.2f, 0.0f, 1.0f));
  }

} // namespace

std::vector<StarVertex> loadStars(const std::string &path)
{
  std::ifstream file(path);
  if (!file)
  {
    throw std::runtime_error("cannot open star data: " + path);
  }

  std::vector<StarVertex> stars;
  std::string line;
  std::getline(file, line); // header
  while (std::getline(file, line))
  {
    float raDeg = 0, decDeg = 0, magnitude = 0, bv = 0;
    if (std::sscanf(line.c_str(), "%f,%f,%f,%f", &raDeg, &decDeg, &magnitude, &bv) != 4)
    {
      continue;
    }

    const float ra = glm::radians(raDeg);
    const float dec = glm::radians(decDeg);
    stars.push_back({
        {std::cos(dec) * std::cos(ra), std::cos(dec) * std::sin(ra), std::sin(dec)},
        magnitude,
        colorFromBV(bv),
    });
  }

  if (stars.empty())
  {
    throw std::runtime_error("no stars found in " + path);
  }
  return stars;
}

double julianDate(std::chrono::system_clock::time_point time)
{
  const std::chrono::duration<double> sinceUnixEpoch = time.time_since_epoch();
  return 2440587.5 + sinceUnixEpoch.count() / 86400.0;
}

double greenwichSiderealDegrees(double jd)
{
  const double degrees = 280.46061837 + 360.98564736629 * (jd - 2451545.0);
  const double wrapped = std::fmod(degrees, 360.0);
  return wrapped < 0 ? wrapped + 360.0 : wrapped;
}

glm::mat4 horizontalFromEquatorial(double latitudeDeg, double longitudeDeg, double jd)
{
  const double latitude = glm::radians(latitudeDeg);
  // Local sidereal time: the right ascension currently crossing the meridian.
  const double sidereal = glm::radians(greenwichSiderealDegrees(jd) + longitudeDeg);

  const float sinLat = static_cast<float>(std::sin(latitude));
  const float cosLat = static_cast<float>(std::cos(latitude));
  const float sinLst = static_cast<float>(std::sin(sidereal));
  const float cosLst = static_cast<float>(std::cos(sidereal));

  // GLM matrices are column-major: each group below is one column.
  return glm::mat4(
      -sinLst, -sinLat * cosLst, cosLat * cosLst, 0.0f,
      cosLst, -sinLat * sinLst, cosLat * sinLst, 0.0f,
      0.0f, cosLat, sinLat, 0.0f,
      0.0f, 0.0f, 0.0f, 1.0f);
}
