# Why we started RSI-3D
By RSI-3D Team

**RSI-3D is an open research initiative for 3D vision.** We want to work with researchers around the world to explore how AI agents can conduct scientific research autonomously, what it would take to achieve recursive self-improvement (RSI), and how these capabilities can advance 3D vision.

We envision researchers choosing the questions worth pursuing and deciding what evidence would support an answer. AI agents propose hypotheses, modify algorithms and run experiments on their own. An idea one team has tested, even an experiment that fell short, can help another team decide where to look next.

We want that collaboration to continue across teams and models. We are starting with two connected efforts.

**RSI-3D Bench** is a benchmark our team will build and maintain over time. We use real research problems to evaluate how well agents identify bottlenecks, form hypotheses, improve algorithms and transfer those improvements to unseen data. Our first track focuses on Gaussian Splatting. We plan to expand to a broader range of problems in 3D reconstruction, understanding and generation.

**RSI-3D Open Research** is an invitation to build that research record together. We welcome new scientific questions, algorithms, experimental histories and accounts of what worked and what failed. Our first project, **Agentic GS**, began with a submission to the benchmark and explored how ideas from several agents could inform a new approach to 3D reconstruction.

![The Agentic GS research workflow. Researchers set objectives and review the evidence. Agents design experiments, test changes and revise the algorithm.](research-en.png)

## How RSI-3D Bench evaluates autonomous research

Researchers provide starting code, a research goal and the criteria for success. Agents get one GPU and one to six hours per task, including compilation, debugging and evaluation. They decide where to start, how to test their hypotheses and what to try next. The coding agents’ own model weights stay fixed throughout.

Our first Gaussian Splatting track covers training, rendering, pruning and feedforward reconstruction. **Eleven agents each completed eight tasks.** We froze the best qualifying version from each development run and independently retested it on previously unseen scenes with three random seeds. **Of the 88 submissions, 84 passed the hidden checks.**

![Cost versus performance. Each point pairs the estimated API cost for eight tasks with an agent’s mean hidden score.](cost-en.png)

The line connects the highest-scoring choices at successive budgets. Under default scoring, GPT-6.3 Astra led with 76.53 points at an estimated API cost of $175.42 across eight tasks. Gemini 4 Neon scored 64.67 at about $131. The estimates use recorded API usage and exclude GPU costs.

### What we found

![Agents can rethink computation, improve the quality–efficiency trade-off and generalize to unseen scenes.](findings-en.png)

![The full leaderboard for all 11 agents on the eight Gaussian Splatting tasks.](leaderboard-en.png)

GPT-6.3 Astra achieved the best qualifying result on seven tasks. On the eighth, GPT-6.2 Astra cut peak GPU memory for tttLRM to about one sixteenth of the baseline. Red entries in the leaderboard missed a constraint. The default score retains their measured gains and weights all eight tasks equally.

### How many steps can an agent skip?

In FreeTimeGS, a dynamic scene reconstruction system, GPT-6.3 Astra cut training from 30,000 steps to 29,200, a reduction of just 2.7%. Early in training it sampled one random pixel per 2×2 block, then restored full sampling. It also fused motion gradient computation and parameter updates in one CUDA kernel. On unseen scenes, training was **13.50× faster**.

### How consistently do improvements transfer?

GPT-6.2 Astra, GPT-6.3 Astra, GPT-6.2 Sol and Gemini 4 Neon passed all five speed tasks. Each achieved at least a 2× speedup on every one of 54 paired measurements across tasks, scenes and random seeds.

Could agents also improve image quality? Of the 55 speed submissions, eight passed all checks, averaged at least a 2× speedup on each seed and improved mean PSNR, SSIM and LPIPS. We then asked for a 2× speedup and gains in all three quality metrics on every scene, averaging the three seeds within each scene. **Only Gemini 4 Carbon’s tttLRM inference submission met that stronger criterion.**

### From a benchmark result to a new experiment

![Three hours of FastGS training optimization. Each trajectory follows an agent’s best qualifying result so far.](fastgs-en.png)

During the FastGS training task, GPT-6.3 Astra reached a 17.63× speedup but missed the quality threshold on two scenes. The selected submission, trial 101, cut training from 30,000 steps to 9,420. The agent changed resolution and pixel sampling in stages and rewrote CUDA kernels for projection, blending and parameter updates.

That version trained 17.34× faster in development. On unseen scenes it retained a **15.18× average speedup** and improved all three image quality metrics on average. This gave us a starting point for the next study.

## The first RSI-3D Open Research project

**How good a 3D scene can an agent fit in one second?** We gave a new round of agents the code from trial 101 and asked them to find out. That was the beginning of Agentic GS.

We also wanted to know what one round of research should pass on to the next. We held the starting code, model and one-second fitting budget fixed. GPT-6.3 Astra had six hours per condition. We varied which experiments it could consult, selected each version by its combined score and compared image quality using PSNR. Higher PSNR means the rendered image more closely matches the photograph.

Three of the [five conditions](https://github.com/RSI-3D/RSI-3D/blob/main/open-research/agentic-gs/study/README.md) illustrate the choice.

- With no research history, the selected version averaged **27.451 dB**.
- With 76 selected submissions from five models, it averaged **27.835 dB**.
- With all 2,041 records from those five models, it averaged **27.429 dB**.

The selected submissions led the no-history run by 0.384 dB. We ran each research condition once, so we do not yet know how often that advantage would recur. One question remains open. Given the same 2,041 records, could an agent identify which changes are worth testing under new constraints?

## Agentic GS Fast

Three instances of GPT-6.3 Astra started from the same code developed with the selected submissions. Each worked on a different fitting budget of half a second, one second or ten seconds. They exchanged code and experimental records after two and four hours to test ideas across budgets. After six hours, the three branches became Agentic GS Fast.

![Agentic GS Fast at three training budgets alongside 11 reproduced configurations across all 13 scenes.](fast-en.png)

On a single RTX 4090, the half-second version averaged **28.576 dB in 0.453 seconds**, the one-second version **29.125 dB in 0.876 seconds**, and the ten-second version **29.466 dB in 9.734 seconds**.

For Fast, the clock starts with shared inputs ready on the GPU and stops at model delivery. Loading, pose estimation and common initialization are excluded. Other methods in the chart use different [timing boundaries](https://github.com/RSI-3D/RSI-3D/blob/main/open-research/agentic-gs/docs/PROTOCOL.md).

### What if we just gave the one-second version nine more seconds?

We kept its model capacity, learning rate and renderer fixed and extended the training deadline to ten seconds. We paired it with the version developed specifically for that budget. Over four seeds, the dedicated ten-second version gained **0.342 dB** in mean PSNR. The extended one-second version rendered at a **54.1%** higher frame rate.

The choice depends on how the scene will be used. If the viewer will move through the scene frequently, the higher frame rate may well be worth it.

### Bringing back the grain in a wooden table

Imagine a model that gets the shape of a wooden table right, but the grain still looks blurry. Would you spend more bytes on the Gaussians themselves or keep a separate record of the colors the model got wrong?

We can see the effect on Garden from [Mip-NeRF 360](https://jonbarron.info/mipnerf360/). Both views below use the same one-second Fast model. Turning on color residual correction at render time raised mean PSNR from **27.39 to 28.48 dB** across 24 held-out views.

![The same view of Garden with color residual correction off on the left and on on the right. Scene from Mip-NeRF 360 by Barron and colleagues.](garden-en.webp)

How much space should we allocate to color? In a separate experiment on the half-second branch, we matched the Gaussian count and model size for each scene. One version spent all 98 bytes per Gaussian on its parameters. The other used 56 bytes for parameters and pooled the remaining 42 bytes to store color differences between the training photographs and rendered views. At render time the system uses depth to align these residuals from nearby cameras and restore detail.

Both models averaged 67.05 MB. Allocating space to residuals raised mean PSNR by **0.828 dB**. The gain was 2.473 dB on Bonsai and just 0.008 dB on Playroom. Since color correction adds work to every frame, it would be worth testing how to allocate that computation according to the scene.

## Agentic GS Light

When a scene has to travel to another device, file size matters too. A single agent spent 24 hours developing Agentic GS Light from the one-second Fast code.

![Agentic GS Light on 13 scenes. The horizontal axis shows the actual file size per scene.](light-en.png)

Light fits each scene once, then prunes and fine-tunes in stages to export 11 independently decodable files. The 2 MB target averaged **1.951 MB at 28.700 dB**. The 8 MB target averaged **7.814 MB at 29.263 dB**. Light has its own fitting and compression process. The one-second Fast budget does not apply to Light. External methods in the chart follow their authors’ evaluation protocols.

**The benchmark holds out entire scenes. Agentic GS holds out camera views within familiar scenes.** All 13 scenes were available during development of Fast and Light. We used seed 0 and evaluated 378 held-out views, averaging within each scene and weighting scenes equally.

## Where the next discovery begins

Would you still spend those 42 bytes on color if you had only a few photographs? With fewer views, there are fewer observations for color correction. Reduce the number of input views in stages, keep model size fixed and repeat the comparison to learn where this choice still pays off.

Any research team can take up that question. We will continue adding tasks and agents to the benchmark. Through Open Research we invite you to bring your own questions, share reproducible algorithms and experiments, and describe the failures that changed your mind.

We want research to evolve through open collaboration. Researchers guide the inquiry, agents conduct experiments, and teams and models learn from each other’s experience. Our long-term aim is for each investigation to give the next one a better starting point, accelerating our collective ability to understand, reconstruct and create three-dimensional worlds.

[Explore RSI-3D Bench](https://github.com/RSI-3D/RSI-3D/blob/main/bench/README.md) · [Reproduce Agentic GS](https://github.com/RSI-3D/RSI-3D/blob/main/open-research/agentic-gs/README.md) · [Join Open Research](https://github.com/RSI-3D/RSI-3D/blob/main/open-research/submissions/README.md)
