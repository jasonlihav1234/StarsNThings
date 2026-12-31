#pragma once

// Star catalogue loading and the astronomy needed to place stars in your sky.

#include <glm/glm.hpp>

#include <chrono>
#include <string>
#include <vector>

// One star as it is stored in the vertex buffer (buffer that GPU uses that stores vertex data for geometry).
struct StarVertex
{
  glm::vec3 direction; // unit vector in equatorial coordinates (J2000)
  float magnitude;     // apparent visual magnitude; smaller is brighter
  glm::vec3 color;     // linear RGB
};

// Reads a CSV of "ra_deg,dec_deg,vmag,bv" rows with one header line.
std::vector<StarVertex> loadStars(const std::string &path);

// Julian date of a UTC time point.
double julianDate(std::chrono::system_clock::time_point time);

// Greenwich mean sidereal time in degrees, in [0, 360).
double greenwichSiderealDegrees(double julianDate);

// Rotation from equatorial coordinates to the observer's horizon coordinates,
// where x points east, y points north and z points straight up.
// Latitude is positive north, longitude is positive east.
glm::mat4 horizontalFromEquatorial(double latitudeDeg, double longitudeDeg, double julianDate);
