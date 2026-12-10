#pragma once

// A short synthesized bell sound, so no audio files are needed.

#include <memory>

class Chime
{
public:
  // If no audio device can be opened, a warning is printed and play() does nothing.
  Chime();
  ~Chime();

  Chime(const Chime &) = delete;
  Chime &operator=(const Chime &) = delete;

  // Starts a note at the given pitch. Safe to call while others are ringing.
  void play(float frequency);

private:
  struct Impl; // keeps miniaudio.h out of this header
  std::unique_ptr<Impl> impl;
};
