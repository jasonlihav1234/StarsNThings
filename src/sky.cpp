#include "sky.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace
{

  // Approximate star color from the B-V color index (blue is negative).
  // turns star's B-V number into an RGB colour (-0.3 = pure blue, 0.4 = pure white, 1.6 = pure orange)
  // B = star brightness through a blue filter, V = brightness through a visual (yellow-green) filter
  // returns a 3D vector which is RGB
  glm::vec3 colorFromBV(float bv)
  {
    // approximate RGB colours of blue, white, orange
    const glm::vec3 blue{0.50f, 0.65f, 1.00f};
    const glm::vec3 white{1.00f, 0.96f, 0.92f};
    const glm::vec3 orange{1.00f, 0.52f, 0.22f};

    if (bv < 0.4f)
    {
      // star's colour is between blue and white since < 0.4f
      // glm::mix can blend two colours at a time, performs linear interpolation
      // glm::mix(x, y, a) -> mix(x, y, a) = x(1 - a) + ya, x = starting balue, y = ending value, a = interpolation factor
      // e.g. glm::mix(blue, white, 0.0f) -> completely blue ==> glm::mix(blue, white, 0.5f) -> 50% blue and 50% white
      // std::clamp(value, minimum, maximum), want our interpolation to stay between 0 and 1
      // calculation maps the range [-0.3, 0.4] -> [0, 1]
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
  std::getline(file, line); // ingest the header
  while (std::getline(file, line))
  {
    // right ascensoin = position around around the celestial sphere
    // declination = how far north or south a star is

    // -90 <= Dec <= 90, +90 = north celesital pole, 0 = celestial equator, -90 = south celestial pole
    // magnitude = -1.5 <= 0 <= 10 -> -1.5 is extremely bright, 10 is dim
    float raDeg = 0, decDeg = 0, magnitude = 0, bv = 0;

    // scanf = from standard input, sscanf = string you already have in memory
    if (std::sscanf(line.c_str(), "%f,%f,%f,%f", &raDeg, &decDeg, &magnitude, &bv) != 4)
    {
      continue;
    }

    // RA and Dec say where a star is located in degrees, graphics program needs to know position in x, y, z not degrees
    // We convert it below, C++ trig functions expect radians
    const float ra = glm::radians(raDeg);
    const float dec = glm::radians(decDeg);

    // x = cos(ra) * cos(dec)
    // y = sin(ra) * cos(dec)
    // z = sin(dec)
    // multiply x and y by dec since they will become smaller the more the stars move north or south from the equator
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

// Converting C++ timestamp into a Julian date
// Julian date used in astronomy, continuous way of representing time
// time_point = timestamp, duration = elapsed time
// julian date measured in days, need to convert the seconds in days
double julianDate(std::chrono::system_clock::time_point time)
{
  const std::chrono::duration<double> sinceUnixEpoch = time.time_since_epoch();
  // julian reference point + time since epoch / seconds in a day
  return 2440587.5 + sinceUnixEpoch.count() / 86400.0;
}

// Find the degree to which the Earth has rotated relative to the stars
double greenwichSiderealDegrees(double jd)
{
  // jd - 2451545.0 = julian date corresponding to J2000.0, give number of days since that epoch
  // 360.98564736629 * (jd - 2451545.0) -> how much Earth has rotated relative to stars since reference epoch
  const double degrees = 280.46061837 + 360.98564736629 * (jd - 2451545.0);
  const double wrapped = std::fmod(degrees, 360.0);
  return wrapped < 0 ? wrapped + 360.0 : wrapped;
}

// Takes stars equatorial coordinates (RA and Declination) and creates a matrix that transforms them into horizontal coordinates (Azimuth, Altitude)
// Use latitude and longitude and current time to work out orientation of local sky

// Already converted ra and decl to x, y, z in global celestial space, now convert them relative to us
glm::mat4 horizontalFromEquatorial(double latitudeDeg, double longitudeDeg, double jd)
{
  const double latitude = glm::radians(latitudeDeg);
  // Local sidereal time: the right ascension currently crossing the meridian.
  const double sidereal = glm::radians(greenwichSiderealDegrees(jd) + longitudeDeg);

  // c++ trig functions returns double so cast to float, glm matrices want floats
  const float sinLat = static_cast<float>(std::sin(latitude));
  const float cosLat = static_cast<float>(std::cos(latitude));
  const float sinLst = static_cast<float>(std::sin(sidereal));
  const float cosLst = static_cast<float>(std::cos(sidereal));

  // GLM matrices are column-major: each group below is one column.
  // column-major = entries are placed column first not row first
  return glm::mat4(
      -sinLst, -sinLat * cosLst, cosLat * cosLst, 0.0f,
      cosLst, -sinLat * sinLst, cosLat * sinLst, 0.0f,
      0.0f, cosLat, sinLat, 0.0f,
      0.0f, 0.0f, 0.0f, 1.0f);
}
