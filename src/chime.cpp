#include "chime.hpp"

#define MINIAUDIO_IMPLEMENTATION
#include <miniaudio.h>

#include <array>
#include <atomic>
#include <cmath>
#include <iostream>

namespace
{

  constexpr ma_uint32 kSampleRate = 48000;
  constexpr float kTau = 6.28318530718f;

  // One ringing note.
  struct Voice
  {
    float frequency = 0.0f;
    float age = -1.0f; // seconds since it started; negative means silent
  };

  float bellSample(const Voice &voice)
  {
    const float t = voice.age;
    const float attack = std::fmin(t / 0.005f, 1.0f); // avoids a click at the start
    const float phase = kTau * voice.frequency * t;

    // The higher overtones fade faster, which gives the bell-like tone.
    return attack * 0.2f *
           (std::sin(phase) * std::exp(-4.0f * t) +
            0.4f * std::sin(2.0f * phase) * std::exp(-7.0f * t) +
            0.2f * std::sin(3.01f * phase) * std::exp(-11.0f * t));
  }

} // namespace

struct Chime::Impl
{
  ma_device device{};
  bool running = false;

  // Written by play(), picked up by the audio thread. Zero means nothing new.
  std::atomic<float> requested{0.0f};

  // Only touched by the audio thread.
  std::array<Voice, 8> voices{};
  size_t nextVoice = 0;

  static void fill(ma_device *device, void *output, const void * /*input*/, ma_uint32 frames)
  {
    Impl &self = *static_cast<Impl *>(device->pUserData);

    const float frequency = self.requested.exchange(0.0f);
    if (frequency > 0.0f)
    {
      self.voices[self.nextVoice] = {frequency, 0.0f};
      self.nextVoice = (self.nextVoice + 1) % self.voices.size();
    }

    float *samples = static_cast<float *>(output); // mono
    for (ma_uint32 i = 0; i < frames; ++i)
    {
      float mixed = 0.0f;
      for (Voice &voice : self.voices)
      {
        if (voice.age < 0.0f)
        {
          continue;
        }
        mixed += bellSample(voice);
        voice.age += 1.0f / kSampleRate;
        if (voice.age > 1.5f)
        {
          voice.age = -1.0f;
        }
      }
      samples[i] = std::fmax(-1.0f, std::fmin(mixed, 1.0f));
    }
  }
};

Chime::Chime() : impl(std::make_unique<Impl>())
{
  ma_device_config config = ma_device_config_init(ma_device_type_playback);
  config.playback.format = ma_format_f32;
  config.playback.channels = 1;
  config.sampleRate = kSampleRate;
  config.dataCallback = Impl::fill;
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
