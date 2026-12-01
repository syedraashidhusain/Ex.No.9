# EXP 9: Exploration of Prompting Techniques for Video Generation

**Date:** 01-12-2026  
**Reg. No.:** 21222504047

## Aim

To explore text-to-video generation tools and understand how carefully designed prompts can reproduce an existing video. The experiment focuses on identifying important visual elements such as objects, colors, lighting, background, camera movement, and animation. Different prompting techniques are tested to generate videos that closely match the reference video.

## Tools and Technologies Used

- **Sora:** AI video generation tool by OpenAI.
- **Runway:** AI platform for generating and editing videos.
- **Kling AI:** Text-to-video and image-to-video generation tool.
- **Stable Video Diffusion:** AI model for generating video frames.
- **Python:** Used to prepare prompts and generate videos programmatically.
- **Google Colab:** Can be used to run video-generation models with suitable GPU resources.

## Procedure

1. Select an existing reference video.
2. Observe the video and identify its main objects and subjects.
3. Analyze the background, colors, lighting, textures, and visual style.
4. Identify camera movements such as zooming, panning, and tracking.
5. Create a basic prompt describing the video.
6. Improve the prompt by adding visual and environmental details.
7. Include movement, camera angles, and duration in the prompt.
8. Generate a video using an AI video-generation tool.
9. Compare the generated video with the original video.
10. Refine the prompt to improve the final result.

## Selected Video: Lion Running in a Savanna

### 1. Video Analysis

**Subject:** A majestic lion running across an open grassland.

**Background:** Wide African savanna with dry grass, distant trees, and mountains.

**Colors:** Golden yellow, brown, orange, and green.

**Lighting:** Warm natural sunlight during sunset.

**Textures:** Detailed lion fur, dry grass, and rocky ground.

**Camera Movement:** Smooth tracking camera following the lion.

**Video Style:** Realistic wildlife documentary.

**Motion:** The lion runs naturally across the grassland while dust rises from the ground.

### 2. Basic Prompt

A lion running through a grassland during sunset.

### 3. Refined Prompt

A majestic golden lion running through a wide African grassland during sunset. Dry grass moves in the wind, and dust rises from the ground as the lion runs. The background contains distant trees and mountains with warm orange sunlight.

### 4. Advanced Prompt

A highly realistic wildlife documentary video showing a powerful golden-brown lion running through an open African savanna during sunset. The lion moves naturally across the dry golden grass, with its mane flowing in the wind and dust rising beneath its paws. The camera smoothly tracks the lion from a side angle. Warm golden sunlight illuminates its detailed fur, while distant trees and mountains create a beautiful natural background. Cinematic lighting, realistic animal movement, smooth camera motion, natural shadows, and professional wildlife cinematography. Duration: 5 seconds.

### 5. Negative Prompt

Blurry video, distorted animal body, extra legs, unnatural movement, unrealistic fur, flickering frames, duplicate animals, artificial colors, and sudden camera movements.

## Prompting Techniques Used

| Technique | Description | Expected Improvement |
|---|---|---|
| Basic Prompting | Simple description of the scene | Creates the basic video |
| Detailed Prompting | Adds colors, lighting, and background | Improves visual details |
| Motion Prompting | Describes running and environmental movement | Improves animation |
| Camera Prompting | Specifies camera angle and tracking | Improves camera movement |
| Style Prompting | Specifies realistic wildlife documentary style | Improves visual appearance |
| Negative Prompting | Specifies unwanted visual elements | Reduces generation errors |

## Python Implementation

The following Python program demonstrates video generation using the CogVideoX model through the Diffusers library.

### Install Required Libraries

```bash
pip install torch diffusers transformers accelerate imageio imageio-ffmpeg
```

### Python Code

Create a file named `video_generation.py`.

```python
import torch
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video

# Define the video generation prompt
prompt = """
A realistic golden lion running through an African
savanna during sunset. Dry grass moves in the wind.
Dust rises beneath its paws. The camera smoothly
tracks the lion from the side. Warm golden lighting,
detailed fur, natural movement and cinematic style.
"""

# Load the pretrained video generation model
pipe = CogVideoXPipeline.from_pretrained(
    "THUDM/CogVideoX-2b",
    torch_dtype=torch.float16
)

# Optimize GPU memory usage
pipe.enable_model_cpu_offload()
pipe.vae.enable_tiling()

# Generate video frames
video = pipe(
    prompt=prompt,
    num_videos_per_prompt=1,
    num_inference_steps=30,
    num_frames=49,
    guidance_scale=6
).frames[0]

# Save the generated video
export_to_video(
    video,
    "generated_lion_video.mp4",
    fps=8
)

print("Video generated successfully!")
print("Saved as generated_lion_video.mp4")
```

**Note:** This implementation requires a compatible GPU or sufficient computing resources. Model downloading, memory requirements, and execution time depend on the system. It generates a video using a pretrained model; it does not automatically reproduce the exact reference video.

## Expected Output

```text
Video generated successfully!

Saved as generated_lion_video.mp4
```

**Generated File:** `generated_lion_video.mp4`

The output is an AI-generated video showing a lion running through a savanna during sunset.

## Comparison Report

| Feature | Original Video | Generated Video |
|---|---|---|
| Main Subject | Lion | Lion |
| Background | African grassland | African grassland |
| Colors | Golden and brown | Golden and brown |
| Lighting | Natural sunlight | Cinematic sunset |
| Movement | Natural running | AI-generated running |
| Camera | Tracking movement | Simulated tracking movement |
| Visual Style | Wildlife video | Realistic AI video |

### Similarities
- Both videos contain a lion as the main subject.
- Both use a grassland environment.
- Similar golden and brown colors are present.
- Both aim to show natural animal movement.

### Differences
- The generated video may have slightly different lion movements.
- Background objects may not appear in exactly the same positions.
- Camera movement and lighting may differ.
- AI-generated videos may contain minor visual distortions.

### Prompt Improvements
The initial prompt was simple and produced a general lion-running scene. Additional details about the lion's appearance, environment, lighting, movement, and camera angle improved the prompt. Negative prompts were also included to reduce unwanted visual errors.

## Result Analysis

The experiment demonstrates that prompt quality plays an important role in AI video generation.

- Basic prompts generate general scenes.
- Detailed prompts improve visual appearance.
- Motion descriptions help guide subject movement.
- Camera instructions improve scene presentation.
- Repeated prompt refinement helps achieve better similarity.

The final result should be evaluated by comparing the original and generated videos side by side.

## Deliverables

1. Original reference video.
2. Final AI-generated video.
3. Basic, refined, and advanced prompts.
4. Python implementation.
5. Comparison report.
6. Observations and prompt improvements.

## Applications of AI Video Generation

- Film and animation production.
- Advertisement and marketing videos.
- Educational content creation.
- Game development.
- Product demonstrations.
- Wildlife and nature documentaries.
- Social media content creation.

## Conclusion

This experiment explored different prompting techniques used in AI-based video generation. By analyzing the reference video and identifying its important visual elements, suitable prompts were created and refined. The experiment demonstrated how descriptions of subjects, colors, lighting, camera movements, and animation can influence the generated video.

It also showed that detailed prompts generally produce better results than simple prompts. Although AI-generated videos may contain differences in movement, background, and visual details, repeated prompt refinement can improve their similarity to the original video. This experiment provided practical knowledge of prompt engineering and its applications in modern video generation systems.

## Result

Successfully explored prompt engineering techniques for AI-based video generation. A reference video was analyzed, multiple prompts were developed, and a Python-based implementation was provided to generate a video using the CogVideoX model.
