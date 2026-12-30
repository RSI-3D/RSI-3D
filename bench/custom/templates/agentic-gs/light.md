# Improve Agentic GS Light (Solo17)

Start from Solo17, the selected Agentic GS Light submission (trial 17). Optimize the rate–distortion score over 0.5–8 MB. The starting codec fits once per scene and exports standalone files as it progressively prunes and refines. Use one shared fit for all 11 nominal sizes. The 0.4 and 10 MB points ensure interpolation coverage. The evaluator uses actual file sizes, including the boundary points. Report actual decodable size and preserve coverage of the full integration interval in each scene. The evaluator builds the codec and measures the compressed streams with the supplied reference implementation in `/support/benchmark.py`.

Edit the encoder and decoder under `/work/src`. Keep the standalone decoding contract. Use only the training views for fitting. Do not use target images or scene-specific presets. Include all required side information in the stream. This is a local study with known scenes. Allow time for a full sweep.
