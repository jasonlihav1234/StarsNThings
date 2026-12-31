#ifndef VULKAN_HPP_NO_STRUCT_CONSTRUCTORS // CMake also defines this
#define VULKAN_HPP_NO_STRUCT_CONSTRUCTORS
#endif
#include <vulkan/vulkan_raii.hpp>

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#define GLM_FORCE_RADIANS
#define GLM_FORCE_DEPTH_ZERO_TO_ONE // Vulkan clip depth is 0..1
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "chime.hpp"
#include "sky.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

/** Shaders
 * - like small programs that are run on the GPU
 * - vertex shader = transform 3D coordinate into screen sapce position for each vertex
 * - fragment (pixel) shader = compute final colour per pixel using textures, lighting math, and uniforms (shared draw constants)
 * - geometry and tessellation shader = adjust or generate triangles on the fly inside pipeline
 * - mesh and ray tracing shaders = replace legacy geometry shaders with task/mesh shaders or trace rays for reflections, shadows anad global illums
 * - compute shaders = run general parallel math (simulations, matrix ops, ML kernels) outside classic triangle pipeline
 */

namespace
{

  constexpr uint32_t kWindowWidth = 1920;
  constexpr uint32_t kWindowHeight = 1080;
  constexpr uint32_t kFramesInFlight = 2;

  // Stars can be selected once the vertical field of view is this narrow (degrees).
  constexpr float kSelectFieldOfView = 50.0f;
  constexpr float kPickRadius = 14.0f; // how close the cursor must be, in pixels

  constexpr std::array kValidationLayers = {"VK_LAYER_KHRONOS_validation"};
  constexpr std::array kDeviceExtensions = {vk::KHRSwapchainExtensionName};

#ifdef NDEBUG
  constexpr bool kEnableValidation = false;
#else
  constexpr bool kEnableValidation = true;
#endif

  // Matches the Camera struct in shaders.slang.
  // data that CPU sends to GPU every frame, shaders know where camera is and how to draw sky
  // GPU cannot read C++ vars, need to copy blocks of bytes into uniform buffer
  // shader will have own struct with same fields in same order
  // glm::vec4 = float4 = x, y, z, w
  // 4x4 matrix multiplcation allows conversion of point from one coordinate system to another
  // rotating, moving, and projection become same operation (matrix * point)
  struct CameraUniform
  {
    glm::mat4 horizontalFromEquatorial; // convert star position from equatotiral (fixed to star, using RA and declination) to horizontal frame (relative to observer)
    glm::mat4 clipFromHorizontal;       // camera projection, takes directions in observer's frame and maps them to clip space, coordinates the GPU uses to determine where something lands on the screen (fov, aspect ratio)
    glm::mat4 horizontalFromClip;       // used to find where the ground is, inverse of above. if dir below horizon, pixel is in ground not sky
    glm::vec4 compass;                  // center x, center y, radius (pixels), heading (radians) -> position and size of on-screen compass, plus way you're facing
    glm::vec4 screen;                   // width and height in pixels; z = time in seconds -> window size, shader can convert between pixels and clip space
    glm::vec4 highlight;                // center x, center y, ring radius (0 = no star) -> drawing a ring around a selected star
  };

  // The buffer is declared after its memory so that it is destroyed first.
  struct Buffer
  {
    vk::raii::DeviceMemory memory = nullptr;
    vk::raii::Buffer handle = nullptr;
  };

  struct Location
  {
    double latitude = 51.48; // Greenwich, unless given on the command line
    double longitude = 0.0;
  };

  class Application
  {
  public:
    explicit Application(Location where)
        : location(where),
          lookAzimuth(where.latitude >= 0 ? 180.0f : 0.0f) // face the equator
    {
    }

    void run()
    {
      stars = loadStars(STAR_DATA_PATH);
      std::cout << "Loaded " << stars.size() << " stars for latitude " << location.latitude
                << ", longitude " << location.longitude << '\n';
      initWindow();
      initVulkan();
      mainLoop();
      cleanup();
    }

  private:
    Location location;
    std::vector<StarVertex> stars;

    // Where the viewer is looking, in degrees. Azimuth is clockwise from north.
    float lookAzimuth;
    float lookAltitude = 30.0f;
    float fieldOfView = 75.0f; // vertical

    Chime chime;
    bool clickPending = false;

    // Members are destroyed in reverse order of declaration, so each object
    // must be declared after everything it depends on.
    GLFWwindow *window = nullptr;
    bool framebufferResized = false;

    vk::raii::Context context;
    vk::raii::Instance instance = nullptr;
    vk::raii::DebugUtilsMessengerEXT debugMessenger = nullptr;
    vk::raii::SurfaceKHR surface = nullptr;
    vk::raii::PhysicalDevice physicalDevice = nullptr;
    uint32_t queueFamily = 0; // used for both graphics and presentation
    vk::raii::Device device = nullptr;
    vk::raii::Queue queue = nullptr;

    vk::raii::SwapchainKHR swapchain = nullptr;
    std::vector<vk::Image> swapchainImages;
    std::vector<vk::raii::ImageView> swapchainImageViews;
    vk::SurfaceFormatKHR swapchainFormat;
    vk::Extent2D swapchainExtent;

    vk::raii::DescriptorSetLayout descriptorSetLayout = nullptr;
    vk::raii::PipelineLayout pipelineLayout = nullptr;
    vk::raii::Pipeline starPipeline = nullptr;
    vk::raii::Pipeline groundPipeline = nullptr;
    vk::raii::Pipeline compassPipeline = nullptr;
    vk::raii::Pipeline highlightPipeline = nullptr;

    Buffer vertexBuffer;
    std::vector<Buffer> uniformBuffers; // one per frame in flight
    std::vector<void *> uniformMapped;
    vk::raii::DescriptorPool descriptorPool = nullptr;
    std::vector<vk::raii::DescriptorSet> descriptorSets;

    vk::raii::CommandPool commandPool = nullptr;
    std::vector<vk::raii::CommandBuffer> commandBuffers;

    std::vector<vk::raii::Semaphore> imageAvailable; // one per frame in flight
    std::vector<vk::raii::Semaphore> renderFinished; // one per swapchain image
    std::vector<vk::raii::Fence> inFlight;           // one per frame in flight
    uint32_t currentFrame = 0;

    // ---- Window ------------------------------------------------------------

    void initWindow()
    {
      glfwSetErrorCallback([](int code, const char *description)
                           { std::cerr << "GLFW error " << code << ": " << description << '\n'; });
      if (!glfwInit())
      {
        throw std::runtime_error("failed to initialize GLFW");
      }

      glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
      window = glfwCreateWindow(kWindowWidth, kWindowHeight, "StarsNThings", nullptr, nullptr);
      if (!window)
      {
        throw std::runtime_error("failed to create window");
      }

      glfwSetWindowUserPointer(window, this);
      glfwSetFramebufferSizeCallback(window, [](GLFWwindow *w, int, int)
                                     { static_cast<Application *>(glfwGetWindowUserPointer(w))->framebufferResized = true; });
      glfwSetMouseButtonCallback(window, [](GLFWwindow *w, int button, int action, int)
                                 {
                                   if (button == GLFW_MOUSE_BUTTON_LEFT && action == GLFW_PRESS)
                                   {
                                     static_cast<Application *>(glfwGetWindowUserPointer(w))->clickPending = true;
                                   } });
    }

    // ---- Vulkan setup ------------------------------------------------------

    void initVulkan()
    {
      createInstance();
      setupDebugMessenger();
      createSurface();
      pickPhysicalDevice();
      createLogicalDevice();
      createSwapchain();
      createImageViews();
      createDescriptorSetLayout();
      createPipelineLayout();
      createPipelines();
      createCommandPool();
      createVertexBuffer();
      createUniformBuffers();
      createDescriptorSets();
      createCommandBuffers();
      createSyncObjects();
    }

    void createInstance()
    {
      if (kEnableValidation && !validationLayersSupported())
      {
        throw std::runtime_error("validation layers requested but not available");
      }

      const vk::ApplicationInfo appInfo{
          .pApplicationName = "StarsNThings",
          .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
          .pEngineName = "No Engine",
          .engineVersion = VK_MAKE_VERSION(0, 1, 0),
          .apiVersion = vk::ApiVersion13,
      };

      const std::vector<const char *> extensions = requiredInstanceExtensions();
      vk::InstanceCreateInfo createInfo{
          .pApplicationInfo = &appInfo,
          .enabledExtensionCount = static_cast<uint32_t>(extensions.size()),
          .ppEnabledExtensionNames = extensions.data(),
      };

      // Chaining the messenger info also reports problems that happen inside
      // vkCreateInstance and vkDestroyInstance.
      const vk::DebugUtilsMessengerCreateInfoEXT debugInfo = debugMessengerCreateInfo();
      if (kEnableValidation)
      {
        createInfo.enabledLayerCount = static_cast<uint32_t>(kValidationLayers.size());
        createInfo.ppEnabledLayerNames = kValidationLayers.data();
        createInfo.pNext = &debugInfo;
      }

      instance = vk::raii::Instance(context, createInfo);
    }

    bool validationLayersSupported() const
    {
      const auto available = context.enumerateInstanceLayerProperties();
      return std::ranges::all_of(kValidationLayers, [&](const char *wanted)
                                 { return std::ranges::any_of(available, [&](const vk::LayerProperties &layer)
                                                              { return std::strcmp(layer.layerName, wanted) == 0; }); });
    }

    static std::vector<const char *> requiredInstanceExtensions()
    {
      uint32_t count = 0;
      const char **glfwExtensions = glfwGetRequiredInstanceExtensions(&count);
      if (!glfwExtensions)
      {
        throw std::runtime_error("GLFW found no Vulkan surface support");
      }

      std::vector<const char *> extensions(glfwExtensions, glfwExtensions + count);
      if (kEnableValidation)
      {
        extensions.push_back(vk::EXTDebugUtilsExtensionName);
      }
      return extensions;
    }

    // ---- Validation --------------------------------------------------------

    static VKAPI_ATTR vk::Bool32 VKAPI_CALL debugCallback(
        vk::DebugUtilsMessageSeverityFlagBitsEXT severity,
        vk::DebugUtilsMessageTypeFlagsEXT type,
        const vk::DebugUtilsMessengerCallbackDataEXT *data,
        void * /*userData*/)
    {
      std::cerr << "[vulkan " << vk::to_string(severity) << ' ' << vk::to_string(type) << "] "
                << data->pMessage << '\n';
      return vk::False;
    }

    static vk::DebugUtilsMessengerCreateInfoEXT debugMessengerCreateInfo()
    {
      using Severity = vk::DebugUtilsMessageSeverityFlagBitsEXT;
      using Type = vk::DebugUtilsMessageTypeFlagBitsEXT;
      return {
          .messageSeverity = Severity::eWarning | Severity::eError,
          .messageType = Type::eGeneral | Type::eValidation | Type::ePerformance,
          .pfnUserCallback = &debugCallback,
      };
    }

    void setupDebugMessenger()
    {
      if (kEnableValidation)
      {
        debugMessenger = instance.createDebugUtilsMessengerEXT(debugMessengerCreateInfo());
      }
    }

    // ---- Surface and device ------------------------------------------------

    void createSurface()
    {
      VkSurfaceKHR rawSurface = VK_NULL_HANDLE;
      if (glfwCreateWindowSurface(*instance, window, nullptr, &rawSurface) != VK_SUCCESS)
      {
        throw std::runtime_error("failed to create window surface");
      }
      surface = vk::raii::SurfaceKHR(instance, rawSurface);
    }

    void pickPhysicalDevice()
    {
      int bestScore = -1;
      for (const vk::raii::PhysicalDevice &candidate : instance.enumeratePhysicalDevices())
      {
        uint32_t family = 0;
        if (!isDeviceSuitable(candidate, family))
        {
          continue;
        }

        const int score = scoreDevice(candidate);
        if (score > bestScore)
        {
          bestScore = score;
          physicalDevice = candidate;
          queueFamily = family;
        }
      }

      if (bestScore < 0)
      {
        throw std::runtime_error("no suitable GPU found");
      }
      std::cout << "Using GPU: " << physicalDevice.getProperties().deviceName.data() << '\n';
    }

    bool isDeviceSuitable(const vk::raii::PhysicalDevice &candidate, uint32_t &family) const
    {
      if (candidate.getProperties().apiVersion < vk::ApiVersion13)
      {
        return false;
      }
      if (!findQueueFamily(candidate, family) || !deviceExtensionsSupported(candidate))
      {
        return false;
      }
      if (candidate.getSurfaceFormatsKHR(*surface).empty() ||
          candidate.getSurfacePresentModesKHR(*surface).empty())
      {
        return false;
      }

      const auto features = candidate.getFeatures2<vk::PhysicalDeviceFeatures2,
                                                   vk::PhysicalDeviceVulkan13Features>();
      const auto &vulkan13 = features.get<vk::PhysicalDeviceVulkan13Features>();
      return vulkan13.dynamicRendering && vulkan13.synchronization2 &&
             features.get<vk::PhysicalDeviceFeatures2>().features.largePoints;
    }

    static int scoreDevice(const vk::raii::PhysicalDevice &candidate)
    {
      switch (candidate.getProperties().deviceType)
      {
      case vk::PhysicalDeviceType::eDiscreteGpu:
        return 2;
      case vk::PhysicalDeviceType::eIntegratedGpu:
        return 1;
      default:
        return 0;
      }
    }

    bool findQueueFamily(const vk::raii::PhysicalDevice &candidate, uint32_t &family) const
    {
      const auto families = candidate.getQueueFamilyProperties();
      for (uint32_t i = 0; i < families.size(); ++i)
      {
        if ((families[i].queueFlags & vk::QueueFlagBits::eGraphics) &&
            candidate.getSurfaceSupportKHR(i, *surface))
        {
          family = i;
          return true;
        }
      }
      return false;
    }

    static bool deviceExtensionsSupported(const vk::raii::PhysicalDevice &candidate)
    {
      const auto available = candidate.enumerateDeviceExtensionProperties();
      return std::ranges::all_of(kDeviceExtensions, [&](const char *wanted)
                                 { return std::ranges::any_of(available, [&](const vk::ExtensionProperties &extension)
                                                              { return std::strcmp(extension.extensionName, wanted) == 0; }); });
    }

    void createLogicalDevice()
    {
      const float priority = 1.0f;
      const vk::DeviceQueueCreateInfo queueInfo{
          .queueFamilyIndex = queueFamily,
          .queueCount = 1,
          .pQueuePriorities = &priority,
      };

      const vk::StructureChain<vk::DeviceCreateInfo, vk::PhysicalDeviceFeatures2,
                               vk::PhysicalDeviceVulkan13Features>
          chain{
              {
                  .queueCreateInfoCount = 1,
                  .pQueueCreateInfos = &queueInfo,
                  .enabledExtensionCount = static_cast<uint32_t>(kDeviceExtensions.size()),
                  .ppEnabledExtensionNames = kDeviceExtensions.data(),
              },
              {.features = {.largePoints = vk::True}},
              {
                  .synchronization2 = vk::True,
                  .dynamicRendering = vk::True,
              },
      };

      device = vk::raii::Device(physicalDevice, chain.get<vk::DeviceCreateInfo>());
      queue = device.getQueue(queueFamily, 0);
    }

    // ---- Swapchain ---------------------------------------------------------

    void createSwapchain()
    {
      const auto capabilities = physicalDevice.getSurfaceCapabilitiesKHR(*surface);
      swapchainFormat = chooseSurfaceFormat(physicalDevice.getSurfaceFormatsKHR(*surface));
      swapchainExtent = chooseExtent(capabilities);

      uint32_t imageCount = capabilities.minImageCount + 1;
      if (capabilities.maxImageCount > 0)
      { // 0 means no upper limit
        imageCount = std::min(imageCount, capabilities.maxImageCount);
      }

      const vk::SwapchainCreateInfoKHR createInfo{
          .surface = *surface,
          .minImageCount = imageCount,
          .imageFormat = swapchainFormat.format,
          .imageColorSpace = swapchainFormat.colorSpace,
          .imageExtent = swapchainExtent,
          .imageArrayLayers = 1,
          .imageUsage = vk::ImageUsageFlagBits::eColorAttachment,
          .imageSharingMode = vk::SharingMode::eExclusive,
          .preTransform = capabilities.currentTransform,
          .compositeAlpha = vk::CompositeAlphaFlagBitsKHR::eOpaque,
          .presentMode = choosePresentMode(physicalDevice.getSurfacePresentModesKHR(*surface)),
          .clipped = vk::True,
      };

      swapchain = device.createSwapchainKHR(createInfo);
      swapchainImages = swapchain.getImages();
    }

    static vk::SurfaceFormatKHR chooseSurfaceFormat(const std::vector<vk::SurfaceFormatKHR> &formats)
    {
      for (const auto &format : formats)
      {
        if (format.format == vk::Format::eB8G8R8A8Srgb &&
            format.colorSpace == vk::ColorSpaceKHR::eSrgbNonlinear)
        {
          return format;
        }
      }
      return formats.front();
    }

    static vk::PresentModeKHR choosePresentMode(const std::vector<vk::PresentModeKHR> &modes)
    {
      if (std::ranges::find(modes, vk::PresentModeKHR::eMailbox) != modes.end())
      {
        return vk::PresentModeKHR::eMailbox;
      }
      return vk::PresentModeKHR::eFifo; // always available
    }

    vk::Extent2D chooseExtent(const vk::SurfaceCapabilitiesKHR &capabilities) const
    {
      if (capabilities.currentExtent.width != std::numeric_limits<uint32_t>::max())
      {
        return capabilities.currentExtent;
      }

      int width = 0;
      int height = 0;
      glfwGetFramebufferSize(window, &width, &height);
      return {
          std::clamp(static_cast<uint32_t>(width),
                     capabilities.minImageExtent.width, capabilities.maxImageExtent.width),
          std::clamp(static_cast<uint32_t>(height),
                     capabilities.minImageExtent.height, capabilities.maxImageExtent.height),
      };
    }

    void createImageViews()
    {
      for (const vk::Image image : swapchainImages)
      {
        const vk::ImageViewCreateInfo createInfo{
            .image = image,
            .viewType = vk::ImageViewType::e2D,
            .format = swapchainFormat.format,
            .subresourceRange = colorRange(),
        };
        swapchainImageViews.push_back(device.createImageView(createInfo));
      }
    }

    static vk::ImageSubresourceRange colorRange()
    {
      return {
          .aspectMask = vk::ImageAspectFlagBits::eColor,
          .levelCount = 1,
          .layerCount = 1,
      };
    }

    void recreateSwapchain()
    {
      // A minimized window has a zero-sized framebuffer; wait until it is back.
      int width = 0;
      int height = 0;
      glfwGetFramebufferSize(window, &width, &height);
      while ((width == 0 || height == 0) && !glfwWindowShouldClose(window))
      {
        glfwWaitEvents();
        glfwGetFramebufferSize(window, &width, &height);
      }
      if (glfwWindowShouldClose(window))
      {
        return;
      }

      device.waitIdle();

      swapchainImageViews.clear();
      swapchain = nullptr; // a surface can only have one active swapchain

      createSwapchain();
      createImageViews();
      createSyncObjects(); // the image count may have changed
    }

    // ---- Pipeline ----------------------------------------------------------

    void createDescriptorSetLayout()
    {
      const vk::DescriptorSetLayoutBinding cameraBinding{
          .binding = 0,
          .descriptorType = vk::DescriptorType::eUniformBuffer,
          .descriptorCount = 1,
          .stageFlags = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
      };
      descriptorSetLayout = device.createDescriptorSetLayout({
          .bindingCount = 1,
          .pBindings = &cameraBinding,
      });
    }

    vk::raii::ShaderModule loadShaderModule(const std::string &path) const
    {
      std::ifstream file(path, std::ios::binary | std::ios::ate);
      if (!file)
      {
        throw std::runtime_error("cannot open shader: " + path);
      }

      const auto size = static_cast<size_t>(file.tellg());
      std::vector<uint32_t> code(size / sizeof(uint32_t));
      file.seekg(0);
      file.read(reinterpret_cast<char *>(code.data()), static_cast<std::streamsize>(size));

      return device.createShaderModule({.codeSize = size, .pCode = code.data()});
    }

    void createPipelineLayout()
    {
      pipelineLayout = device.createPipelineLayout({
          .setLayoutCount = 1,
          .pSetLayouts = &*descriptorSetLayout,
      });
    }

    void createPipelines()
    {
      const vk::raii::ShaderModule shader = loadShaderModule(SHADER_PATH);

      const vk::VertexInputBindingDescription binding{
          .binding = 0,
          .stride = sizeof(StarVertex),
          .inputRate = vk::VertexInputRate::eVertex,
      };
      const std::array attributes = {
          vk::VertexInputAttributeDescription{.location = 0, .binding = 0, .format = vk::Format::eR32G32B32Sfloat, .offset = offsetof(StarVertex, direction)},
          vk::VertexInputAttributeDescription{.location = 1, .binding = 0, .format = vk::Format::eR32Sfloat, .offset = offsetof(StarVertex, magnitude)},
          vk::VertexInputAttributeDescription{.location = 2, .binding = 0, .format = vk::Format::eR32G32B32Sfloat, .offset = offsetof(StarVertex, color)},
      };
      const vk::PipelineVertexInputStateCreateInfo vertexInput{
          .vertexBindingDescriptionCount = 1,
          .pVertexBindingDescriptions = &binding,
          .vertexAttributeDescriptionCount = static_cast<uint32_t>(attributes.size()),
          .pVertexAttributeDescriptions = attributes.data(),
      };

      // Additive blending: overlapping stars add their light together.
      starPipeline = createPipeline(shader, "vertMain", "fragMain", vertexInput,
                                    vk::PrimitiveTopology::ePointList, vk::BlendFactor::eOne,
                                    vk::BlendFactor::eOne);

      highlightPipeline = createPipeline(shader, "highlightVert", "highlightFrag", {},
                                         vk::PrimitiveTopology::eTriangleList,
                                         vk::BlendFactor::eSrcAlpha, vk::BlendFactor::eOneMinusSrcAlpha);

      // The ground and compass generate their own vertices and paint over the sky.
      groundPipeline = createPipeline(shader, "groundVert", "groundFrag", {},
                                      vk::PrimitiveTopology::eTriangleList,
                                      vk::BlendFactor::eSrcAlpha, vk::BlendFactor::eOneMinusSrcAlpha);
      compassPipeline = createPipeline(shader, "compassVert", "compassFrag", {},
                                       vk::PrimitiveTopology::eTriangleList,
                                       vk::BlendFactor::eSrcAlpha, vk::BlendFactor::eOneMinusSrcAlpha);
    }

    vk::raii::Pipeline createPipeline(const vk::raii::ShaderModule &shader,
                                      const char *vertexEntry, const char *fragmentEntry,
                                      const vk::PipelineVertexInputStateCreateInfo &vertexInput,
                                      vk::PrimitiveTopology topology,
                                      vk::BlendFactor sourceFactor,
                                      vk::BlendFactor destinationFactor) const
    {
      const std::array stages = {
          vk::PipelineShaderStageCreateInfo{
              .stage = vk::ShaderStageFlagBits::eVertex, .module = *shader, .pName = vertexEntry},
          vk::PipelineShaderStageCreateInfo{
              .stage = vk::ShaderStageFlagBits::eFragment, .module = *shader, .pName = fragmentEntry},
      };

      const vk::PipelineInputAssemblyStateCreateInfo inputAssembly{.topology = topology};
      const vk::PipelineViewportStateCreateInfo viewportState{.viewportCount = 1, .scissorCount = 1};
      const vk::PipelineRasterizationStateCreateInfo rasterization{
          .polygonMode = vk::PolygonMode::eFill,
          .cullMode = vk::CullModeFlagBits::eNone,
          .lineWidth = 1.0f,
      };
      const vk::PipelineMultisampleStateCreateInfo multisample{
          .rasterizationSamples = vk::SampleCountFlagBits::e1,
      };

      const vk::PipelineColorBlendAttachmentState blendAttachment{
          .blendEnable = vk::True,
          .srcColorBlendFactor = sourceFactor,
          .dstColorBlendFactor = destinationFactor,
          .colorBlendOp = vk::BlendOp::eAdd,
          .srcAlphaBlendFactor = vk::BlendFactor::eOne,
          .dstAlphaBlendFactor = vk::BlendFactor::eZero,
          .alphaBlendOp = vk::BlendOp::eAdd,
          .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                            vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA,
      };
      const vk::PipelineColorBlendStateCreateInfo colorBlend{
          .attachmentCount = 1,
          .pAttachments = &blendAttachment,
      };

      const std::array dynamicStates = {vk::DynamicState::eViewport, vk::DynamicState::eScissor};
      const vk::PipelineDynamicStateCreateInfo dynamicState{
          .dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()),
          .pDynamicStates = dynamicStates.data(),
      };

      const vk::StructureChain<vk::GraphicsPipelineCreateInfo, vk::PipelineRenderingCreateInfo> chain{
          {
              .stageCount = static_cast<uint32_t>(stages.size()),
              .pStages = stages.data(),
              .pVertexInputState = &vertexInput,
              .pInputAssemblyState = &inputAssembly,
              .pViewportState = &viewportState,
              .pRasterizationState = &rasterization,
              .pMultisampleState = &multisample,
              .pColorBlendState = &colorBlend,
              .pDynamicState = &dynamicState,
              .layout = *pipelineLayout,
          },
          {
              .colorAttachmentCount = 1,
              .pColorAttachmentFormats = &swapchainFormat.format,
          },
      };
      return device.createGraphicsPipeline(nullptr, chain.get<vk::GraphicsPipelineCreateInfo>());
    }

    // ---- Buffers and descriptors -------------------------------------------

    uint32_t findMemoryType(uint32_t allowedTypes, vk::MemoryPropertyFlags wanted) const
    {
      const auto memory = physicalDevice.getMemoryProperties();
      for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
      {
        if ((allowedTypes & (1u << i)) && (memory.memoryTypes[i].propertyFlags & wanted) == wanted)
        {
          return i;
        }
      }
      throw std::runtime_error("no suitable memory type");
    }

    Buffer createBuffer(vk::DeviceSize size, vk::BufferUsageFlags usage,
                        vk::MemoryPropertyFlags properties) const
    {
      Buffer buffer;
      buffer.handle = device.createBuffer({.size = size, .usage = usage});

      const vk::MemoryRequirements requirements = buffer.handle.getMemoryRequirements();
      buffer.memory = device.allocateMemory({
          .allocationSize = requirements.size,
          .memoryTypeIndex = findMemoryType(requirements.memoryTypeBits, properties),
      });
      buffer.handle.bindMemory(*buffer.memory, 0);
      return buffer;
    }

    void copyBuffer(vk::Buffer source, vk::Buffer destination, vk::DeviceSize size) const
    {
      const vk::raii::CommandBuffers commands(device, {
                                                          .commandPool = *commandPool,
                                                          .level = vk::CommandBufferLevel::ePrimary,
                                                          .commandBufferCount = 1,
                                                      });
      const vk::raii::CommandBuffer &cmd = commands.front();

      cmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
      cmd.copyBuffer(source, destination, vk::BufferCopy{.size = size});
      cmd.end();

      const vk::CommandBufferSubmitInfo commandInfo{.commandBuffer = *cmd};
      queue.submit2(vk::SubmitInfo2{.commandBufferInfoCount = 1, .pCommandBufferInfos = &commandInfo});
      queue.waitIdle();
    }

    // The stars never change, so they are copied once into fast GPU memory
    // through a temporary CPU-visible staging buffer.
    void createVertexBuffer()
    {
      const vk::DeviceSize size = sizeof(StarVertex) * stars.size();
      const auto hostVisible = vk::MemoryPropertyFlagBits::eHostVisible |
                               vk::MemoryPropertyFlagBits::eHostCoherent;

      const Buffer staging = createBuffer(size, vk::BufferUsageFlagBits::eTransferSrc, hostVisible);
      void *data = staging.memory.mapMemory(0, size);
      std::memcpy(data, stars.data(), size);
      staging.memory.unmapMemory();

      vertexBuffer = createBuffer(size,
                                  vk::BufferUsageFlagBits::eTransferDst |
                                      vk::BufferUsageFlagBits::eVertexBuffer,
                                  vk::MemoryPropertyFlagBits::eDeviceLocal);
      copyBuffer(*staging.handle, *vertexBuffer.handle, size);
    }

    void createUniformBuffers()
    {
      for (uint32_t i = 0; i < kFramesInFlight; ++i)
      {
        uniformBuffers.push_back(createBuffer(sizeof(CameraUniform),
                                              vk::BufferUsageFlagBits::eUniformBuffer,
                                              vk::MemoryPropertyFlagBits::eHostVisible |
                                                  vk::MemoryPropertyFlagBits::eHostCoherent));
        // Stays mapped because it is rewritten every frame.
        uniformMapped.push_back(uniformBuffers.back().memory.mapMemory(0, sizeof(CameraUniform)));
      }
    }

    void createDescriptorSets()
    {
      const vk::DescriptorPoolSize poolSize{
          .type = vk::DescriptorType::eUniformBuffer,
          .descriptorCount = kFramesInFlight,
      };
      descriptorPool = device.createDescriptorPool({
          .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
          .maxSets = kFramesInFlight,
          .poolSizeCount = 1,
          .pPoolSizes = &poolSize,
      });

      const std::vector<vk::DescriptorSetLayout> layouts(kFramesInFlight, *descriptorSetLayout);
      descriptorSets = device.allocateDescriptorSets({
          .descriptorPool = *descriptorPool,
          .descriptorSetCount = kFramesInFlight,
          .pSetLayouts = layouts.data(),
      });

      for (uint32_t i = 0; i < kFramesInFlight; ++i)
      {
        const vk::DescriptorBufferInfo bufferInfo{
            .buffer = *uniformBuffers[i].handle,
            .range = sizeof(CameraUniform),
        };
        device.updateDescriptorSets(vk::WriteDescriptorSet{
                                        .dstSet = *descriptorSets[i],
                                        .dstBinding = 0,
                                        .descriptorCount = 1,
                                        .descriptorType = vk::DescriptorType::eUniformBuffer,
                                        .pBufferInfo = &bufferInfo,
                                    },
                                    nullptr);
      }
    }

    // ---- Star selection ----------------------------------------------------

    // The cursor position in framebuffer pixels, if it is over the window.
    std::optional<glm::vec2> cursorPixels() const
    {
      int width = 0;
      int height = 0;
      glfwGetWindowSize(window, &width, &height);
      if (!glfwGetWindowAttrib(window, GLFW_HOVERED) || width == 0 || height == 0)
      {
        return std::nullopt;
      }

      double x = 0;
      double y = 0;
      glfwGetCursorPos(window, &x, &y);
      // Window and framebuffer sizes differ on scaled (HiDPI) displays.
      return glm::vec2(x * swapchainExtent.width / width, y * swapchainExtent.height / height);
    }

    struct PickedStar
    {
      const StarVertex *star;
      glm::vec2 position; // framebuffer pixels
    };

    // Finds the visible star closest to the cursor, using the same transforms
    // as the vertex shader.
    std::optional<PickedStar> pickStar(const CameraUniform &uniform) const
    {
      const std::optional<glm::vec2> cursor = cursorPixels();
      if (fieldOfView > kSelectFieldOfView || !cursor)
      {
        return std::nullopt;
      }
      // The compass covers the stars behind it.
      if (glm::distance(*cursor, glm::vec2(uniform.compass.x, uniform.compass.y)) < uniform.compass.z)
      {
        return std::nullopt;
      }

      std::optional<PickedStar> best;
      float bestDistance = kPickRadius;
      for (const StarVertex &star : stars)
      {
        const glm::vec4 local = uniform.horizontalFromEquatorial * glm::vec4(star.direction, 1.0f);
        const glm::vec4 clip = uniform.clipFromHorizontal * local;
        if (local.z < 0.0f || clip.w <= 0.0f)
        {
          continue; // below the horizon or behind the viewer
        }

        const glm::vec2 position = (glm::vec2(clip) / clip.w * 0.5f + 0.5f) *
                                   glm::vec2(uniform.screen);
        const float distance = glm::distance(*cursor, position);
        if (distance < bestDistance)
        {
          bestDistance = distance;
          best = PickedStar{&star, position};
        }
      }
      return best;
    }

    // Brighter stars ring lower. Notes come from a pentatonic scale, so any
    // sequence of clicks sounds pleasant.
    static float starPitch(const StarVertex &star)
    {
      constexpr std::array semitones = {0, 2, 4, 7, 9};
      const int step = std::clamp(static_cast<int>((star.magnitude + 1.5f) * 1.5f), 0, 14);
      const int note = 12 * (step / 5) + semitones[step % 5];
      return 261.63f * std::pow(2.0f, static_cast<float>(note) / 12.0f); // from middle C
    }

    // Sets the highlight ring and handles a click on the highlighted star.
    void updateSelection(CameraUniform &uniform)
    {
      if (const std::optional<PickedStar> picked = pickStar(uniform))
      {
        uniform.highlight = {picked->position.x, picked->position.y, 18.0f, 0.0f};
        if (clickPending)
        {
          chime.play(starPitch(*picked->star));
        }
      }
      clickPending = false;
    }

    // ---- Per-frame camera --------------------------------------------------

    void updateUniformBuffer()
    {
      const float azimuth = glm::radians(lookAzimuth);
      const float altitude = glm::radians(lookAltitude);
      const glm::vec3 forward{std::cos(altitude) * std::sin(azimuth),
                              std::cos(altitude) * std::cos(azimuth),
                              std::sin(altitude)};

      const float aspect = static_cast<float>(swapchainExtent.width) /
                           static_cast<float>(swapchainExtent.height);
      glm::mat4 projection = glm::perspective(glm::radians(fieldOfView), aspect, 0.1f, 10.0f);
      projection[1][1] *= -1.0f; // Vulkan's Y axis points down

      const glm::mat4 clipFromHorizontal =
          projection * glm::lookAt(glm::vec3(0.0f), forward, glm::vec3(0.0f, 0.0f, 1.0f));

      // The compass sits in the top-right corner and scales with the window.
      const float width = static_cast<float>(swapchainExtent.width);
      const float height = static_cast<float>(swapchainExtent.height);
      const float radius = std::max(48.0f, 0.1f * std::min(width, height));
      const float margin = 0.25f * radius;

      CameraUniform uniform{
          .horizontalFromEquatorial = horizontalFromEquatorial(
              location.latitude, location.longitude, julianDate(std::chrono::system_clock::now())),
          .clipFromHorizontal = clipFromHorizontal,
          .horizontalFromClip = glm::inverse(clipFromHorizontal),
          .compass = {width - radius - margin, radius + margin, radius, azimuth},
          .screen = {width, height, static_cast<float>(glfwGetTime()), 0.0f},
          .highlight = {0.0f, 0.0f, 0.0f, 0.0f},
      };
      updateSelection(uniform);
      std::memcpy(uniformMapped[currentFrame], &uniform, sizeof(uniform));
    }

    // ---- Commands and synchronization --------------------------------------

    void createCommandPool()
    {
      commandPool = device.createCommandPool({
          .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
          .queueFamilyIndex = queueFamily,
      });
    }

    void createCommandBuffers()
    {
      commandBuffers = vk::raii::CommandBuffers(device, {
                                                            .commandPool = *commandPool,
                                                            .level = vk::CommandBufferLevel::ePrimary,
                                                            .commandBufferCount = kFramesInFlight,
                                                        });
    }

    void createSyncObjects()
    {
      imageAvailable.clear();
      renderFinished.clear();
      inFlight.clear();
      currentFrame = 0;

      for (uint32_t i = 0; i < kFramesInFlight; ++i)
      {
        imageAvailable.push_back(device.createSemaphore({}));
        inFlight.push_back(device.createFence({.flags = vk::FenceCreateFlagBits::eSignaled}));
      }
      for (size_t i = 0; i < swapchainImages.size(); ++i)
      {
        renderFinished.push_back(device.createSemaphore({}));
      }
    }

    // ---- Rendering ---------------------------------------------------------

    // Arrow keys look around; + and - zoom.
    void handleInput(float seconds)
    {
      const auto held = [this](int key)
      { return glfwGetKey(window, key) == GLFW_PRESS ? 1.0f : 0.0f; };

      const float turn = fieldOfView * seconds; // slower when zoomed in
      lookAzimuth += (held(GLFW_KEY_RIGHT) - held(GLFW_KEY_LEFT)) * turn;
      lookAltitude += (held(GLFW_KEY_UP) - held(GLFW_KEY_DOWN)) * turn;
      lookAltitude = std::clamp(lookAltitude, -89.0f, 89.0f);
      fieldOfView += (held(GLFW_KEY_MINUS) - held(GLFW_KEY_EQUAL)) * 40.0f * seconds;
      fieldOfView = std::clamp(fieldOfView, 15.0f, 110.0f);
    }

    void mainLoop()
    {
      double previous = glfwGetTime();
      while (!glfwWindowShouldClose(window))
      {
        glfwPollEvents();
        const double now = glfwGetTime();
        handleInput(static_cast<float>(now - previous));
        previous = now;
        drawFrame();
      }
      device.waitIdle();
    }

    void drawFrame()
    {
      constexpr uint64_t noTimeout = std::numeric_limits<uint64_t>::max();

      if (device.waitForFences(*inFlight[currentFrame], vk::True, noTimeout) != vk::Result::eSuccess)
      {
        throw std::runtime_error("failed to wait for fence");
      }

      const auto [acquireResult, imageIndex] =
          swapchain.acquireNextImage(noTimeout, *imageAvailable[currentFrame]);
      if (acquireResult == vk::Result::eErrorOutOfDateKHR)
      {
        recreateSwapchain();
        return;
      }

      // Reset only once we know work will be submitted, or the next wait hangs.
      device.resetFences(*inFlight[currentFrame]);

      updateUniformBuffer();
      recordCommandBuffer(commandBuffers[currentFrame], imageIndex);
      submitFrame(imageIndex);
      presentFrame(imageIndex);
    }

    void recordCommandBuffer(const vk::raii::CommandBuffer &cmd, uint32_t imageIndex) const
    {
      cmd.reset();
      cmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});

      transitionImage(cmd, swapchainImages[imageIndex],
                      vk::ImageLayout::eUndefined, vk::ImageLayout::eColorAttachmentOptimal,
                      vk::PipelineStageFlagBits2::eColorAttachmentOutput, {},
                      vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                      vk::AccessFlagBits2::eColorAttachmentWrite);

      const vk::RenderingAttachmentInfo colorAttachment{
          .imageView = *swapchainImageViews[imageIndex],
          .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
          .loadOp = vk::AttachmentLoadOp::eClear,
          .storeOp = vk::AttachmentStoreOp::eStore,
          .clearValue = vk::ClearColorValue(0.01f, 0.01f, 0.03f, 1.0f),
      };
      cmd.beginRendering({
          .renderArea = {.extent = swapchainExtent},
          .layerCount = 1,
          .colorAttachmentCount = 1,
          .pColorAttachments = &colorAttachment,
      });
      drawScene(cmd);
      cmd.endRendering();

      transitionImage(cmd, swapchainImages[imageIndex],
                      vk::ImageLayout::eColorAttachmentOptimal, vk::ImageLayout::ePresentSrcKHR,
                      vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                      vk::AccessFlagBits2::eColorAttachmentWrite,
                      vk::PipelineStageFlagBits2::eBottomOfPipe, {});

      cmd.end();
    }

    // Draw order matters: each of these paints over the ones before it.
    void drawScene(const vk::raii::CommandBuffer &cmd) const
    {
      cmd.setViewport(0, vk::Viewport{
                             .width = static_cast<float>(swapchainExtent.width),
                             .height = static_cast<float>(swapchainExtent.height),
                             .maxDepth = 1.0f,
                         });
      cmd.setScissor(0, vk::Rect2D{.extent = swapchainExtent});
      cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0,
                             *descriptorSets[currentFrame], nullptr);

      drawStars(cmd);
      drawGround(cmd);
      drawHighlight(cmd);
      drawCompass(cmd);
    }

    void drawStars(const vk::raii::CommandBuffer &cmd) const
    {
      cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *starPipeline);
      cmd.bindVertexBuffers(0, *vertexBuffer.handle, vk::DeviceSize{0});
      cmd.draw(static_cast<uint32_t>(stars.size()), 1, 0, 0);
    }

    void drawGround(const vk::raii::CommandBuffer &cmd) const
    {
      cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *groundPipeline);
      cmd.draw(3, 1, 0, 0); // one triangle covering the screen
    }

    void drawHighlight(const vk::raii::CommandBuffer &cmd) const
    {
      cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *highlightPipeline);
      cmd.draw(6, 1, 0, 0); // the shader hides it when no star is picked
    }

    void drawCompass(const vk::raii::CommandBuffer &cmd) const
    {
      cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *compassPipeline);
      cmd.draw(6, 1, 0, 0); // a square around the dial
    }

    static void transitionImage(const vk::raii::CommandBuffer &cmd, vk::Image image,
                                vk::ImageLayout oldLayout, vk::ImageLayout newLayout,
                                vk::PipelineStageFlags2 srcStage, vk::AccessFlags2 srcAccess,
                                vk::PipelineStageFlags2 dstStage, vk::AccessFlags2 dstAccess)
    {
      const vk::ImageMemoryBarrier2 barrier{
          .srcStageMask = srcStage,
          .srcAccessMask = srcAccess,
          .dstStageMask = dstStage,
          .dstAccessMask = dstAccess,
          .oldLayout = oldLayout,
          .newLayout = newLayout,
          .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
          .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
          .image = image,
          .subresourceRange = colorRange(),
      };
      cmd.pipelineBarrier2({.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier});
    }

    void submitFrame(uint32_t imageIndex) const
    {
      const vk::SemaphoreSubmitInfo waitInfo{
          .semaphore = *imageAvailable[currentFrame],
          .stageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
      };
      const vk::CommandBufferSubmitInfo commandInfo{
          .commandBuffer = *commandBuffers[currentFrame],
      };
      const vk::SemaphoreSubmitInfo signalInfo{
          .semaphore = *renderFinished[imageIndex],
          .stageMask = vk::PipelineStageFlagBits2::eAllCommands,
      };

      queue.submit2(vk::SubmitInfo2{
                        .waitSemaphoreInfoCount = 1,
                        .pWaitSemaphoreInfos = &waitInfo,
                        .commandBufferInfoCount = 1,
                        .pCommandBufferInfos = &commandInfo,
                        .signalSemaphoreInfoCount = 1,
                        .pSignalSemaphoreInfos = &signalInfo,
                    },
                    *inFlight[currentFrame]);
    }

    void presentFrame(uint32_t imageIndex)
    {
      const vk::PresentInfoKHR presentInfo{
          .waitSemaphoreCount = 1,
          .pWaitSemaphores = &*renderFinished[imageIndex],
          .swapchainCount = 1,
          .pSwapchains = &*swapchain,
          .pImageIndices = &imageIndex,
      };

      const vk::Result result = queue.presentKHR(presentInfo);
      currentFrame = (currentFrame + 1) % kFramesInFlight;

      if (result == vk::Result::eErrorOutOfDateKHR || result == vk::Result::eSuboptimalKHR ||
          framebufferResized)
      {
        framebufferResized = false;
        recreateSwapchain();
      }
    }

    // ---- Shutdown ----------------------------------------------------------

    void cleanup()
    {
      // The swapchain and surface must be destroyed before the window they use.
      // Everything else is released by the RAII destructors.
      swapchainImageViews.clear();
      swapchain = nullptr;
      surface = nullptr;

      glfwDestroyWindow(window);
      glfwTerminate();
    }
  };

} // namespace

// Usage: StarsNThings [latitude longitude]
Location parseLocation(int argc, char **argv)
{
  Location location;
  if (argc == 1)
  {
    return location;
  }
  if (argc != 3)
  {
    throw std::runtime_error("usage: StarsNThings [latitude longitude]");
  }

  location.latitude = std::stod(argv[1]);
  location.longitude = std::stod(argv[2]);
  if (std::abs(location.latitude) > 90 || std::abs(location.longitude) > 180)
  {
    throw std::runtime_error("latitude must be within +/-90 and longitude within +/-180");
  }
  return location;
}

int main(int argc, char **argv)
{
  try
  {
    Application app(parseLocation(argc, argv));
    app.run();
  }
  catch (const std::exception &error)
  {
    std::cerr << "Fatal: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
