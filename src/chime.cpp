#include "chime.hpp"

// mini audio is single header, need this macro to generate actual implementaion here, should only be in one cpp file
#define MINIAUDIO_IMPLEMENTATION
#include <miniaudio.h>

#include <array>
#include <atomic>
#include <cmath>
#include <iostream>

// Generates sound mathematically then uses miniaudio library to send sound to output
/**
 * Voice = individual ringing bell
 * bellSample() = mathematically generating a bell sound
 * Impl::fill() = mixing multiple bells into one audio stream
 * Chime:Chime(), play(), and ~Chime() = manage audio device and communicate with audo thread
 */

namespace
{
  // ma_uint32 = miniaudio defined 32 bit integer
  // 48000 samples per second, generate dense sequence of amplitude values to represent sound
  constexpr ma_uint32 kSampleRate = 48000;
  constexpr float kTau = 6.28318530718f; // 2 * pi, y(t) = sin(2 * pi * f * t) -> t = time in seconds, f = frequency in Hertz

  // One ringing note (individual sound that rings)
  // frequency = how quickly a waveform oscillates, higher frequency = higher pitch
  struct Voice
  {
    float frequency = 0.0f;
    float age = -1.0f; // seconds since it started; negative means silent
  };

  // Returns float of waveform's amplitude at current moment
  float bellSample(const Voice &voice)
  {
    const float t = voice.age; // caclculate from it's current age

    // divide elapsed time by 0.005 seconds, return smaller of two floats
    // larger attack = softer start
    const float attack = std::fmin(t / 0.005f, 1.0f); // avoids a click at the start
    const float phase = kTau * voice.frequency * t;   // 2 * pi * f * t

    // The higher overtones fade faster, which gives the bell-like tone.
    /**
     * Fundamental = frequency f, initial relative amplitude = 100%, decays slow
     * Second = frequency 2f, 40%, decay medium
     * Third = frequency 3.01f, 20%, decay fast
     */
    // 3.01f slightly deviated so sounds more realistic than perfect
    // attack prevents sudden onset, 0.2f scales down overall volume
    return attack * 0.15f *
           (std::sin(phase) * std::exp(-4.0f * t) +
            0.4f * std::sin(2.0f * phase) * std::exp(-7.0f * t) +
            0.2f * std::sin(3.01f * phase) * std::exp(-11.0f * t));
  }

} // namespace

// Chime class has pointer to Impl
struct Chime::Impl
{
  // declares miniaudio device, represents actual input/output device
  ma_device device{};
  bool running = false;

  // Written by play(), picked up by the audio thread. Zero means nothing new.
  // two threads, main thread calls play(), audio thread calls fill()
  std::atomic<float> requested{0.0f};

  // Only touched by the audio thread.
  // can have up to 8 voices, might play another note before one has finished, so overlap
  std::array<Voice, 8> voices{};
  size_t nextVoice = 0;

  // When you start audio device, miniaudio creates / managed audio processing thread
  // Periodically calls the callback, gives next batch of audio samples

  // device = pointer to audio device for callback'
  // output = poiter to memory where you write generated audio samples
  // input = input for audio but only doing playback so commented out
  // frame = how many audio frames, for mono 1 frame = 1 sample, for stereo two samples
  static void fill(ma_device *device, void *output, const void * /*input*/, ma_uint32 frames)
  {
    // miniaudio havs user defined pointer inside device where you can store data
    // retrieve it through device->pUserData, cast it to Impl* since it returns void *
    // have to do this since static method doesn't have this pointer
    Impl &self = *static_cast<Impl *>(device->pUserData);

    const float frequency = self.requested.exchange(0.0f);
    if (frequency > 0.0f)
    {
      self.voices[self.nextVoice] = {frequency, 0.0f};
      self.nextVoice = (self.nextVoice + 1) % self.voices.size();
    }

    float *samples = static_cast<float *>(output); // mono
    // loop over the number frames we want,
    for (ma_uint32 i = 0; i < frames; ++i)
    {
      float mixed = 0.0f;
      // for each voice, get 1 sample
      for (Voice &voice : self.voices)
      {
        if (voice.age < 0.0f)
        {
          continue;
        }

        mixed += bellSample(voice);
        voice.age += 1.0f / kSampleRate; // kSampleRate = number of samples per second, by 1 sample age

        if (voice.age > 1.5f) // deactivate long running voices
        {
          voice.age = -1.0f;
        }
      }

      // conventional floating-point audio = -1.0 <= amplitude <= 1.0
      // clamp it so it doesn't exceed this range
      samples[i] = std::fmax(-1.0f, std::fmin(mixed, 1.0f));
    }
  }
};

// this is a ctor initialisation list
Chime::Chime() : impl(std::make_unique<Impl>())
{
  ma_device_config config = ma_device_config_init(ma_device_type_playback);
  config.playback.format = ma_format_f32;
  config.playback.channels = 1; // for mono audio
  config.sampleRate = kSampleRate;
  config.dataCallback = Impl::fill; // when you need more audio samples, call Impl::fill()
  config.pUserData = impl.get();

  if (ma_device_init(nullptr, &config, &impl->device) != MA_SUCCESS)
  {
    std::cerr << "Warning: no audio device; stars will be silent\n";
    return;
  }
  if (ma_device_start(&impl->device) != MA_SUCCESS)
  {
    std::cerr << "Warning: could not start audio; stars will be silent\n";
    ma_device_uninit(&impl->device);
    return;
  }

  impl->running = true;
  std::cout << "Audio: " << ma_get_backend_name(impl->device.pContext->backend) << '\n';
}

Chime::~Chime()
{
  if (impl->running)
  {
    ma_device_uninit(&impl->device); // stops the audio thread
  }
}

void Chime::play(float frequency)
{
  impl->requested.store(frequency);
}
