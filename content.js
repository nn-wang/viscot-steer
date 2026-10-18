window.PAPER_DATA = {
  "meta": {
    "title": "Viscot-steer: Disentangling and Transferring Visual Chain-of-Thought via Activation Steering",
    "name": "Viscot-steer",
    "description": "Training-free transfer of visual chain-of-thought across heterogeneous vision-language models through disentangled, phase-aware activation steering."
  },
  "authors": [
    "Ningning Wang",
    "Beier Zhu",
    "Xingyu Zhu",
    "Kaiyun Yang",
    "Xun Yang"
  ],
  "authorAffiliations": {
    "Ningning Wang": 1,
    "Beier Zhu": 1,
    "Xingyu Zhu": 2,
    "Kaiyun Yang": 1,
    "Xun Yang": 1
  },
  "affiliations": [
    { "id": 1, "name": "University of Science and Technology of China" },
    { "id": 2, "name": "National University of Singapore" }
  ],
  "correspondingAuthors": ["Beier Zhu", "Xun Yang"],
  "abstract": "Visual chain-of-thought, also known as “thinking with images,” enables vision-language models to locate and use visual evidence during reasoning. Acquiring these capabilities usually requires costly post-training tied to a particular backbone. Viscot-steer transfers them through activation steering without updating model parameters. It separates grounding and reasoning into capability-specific vectors, extracts them from specialized source layers, aligns them with the target activation space, and injects each vector only at its corresponding generation phase. Experiments cover high-resolution visual understanding, general visual perception and reasoning, and mathematical visual reasoning, with additional transfer experiments using an alternative source model.",
  "benchmarks": [
    "V*",
    "HR-Bench 4K",
    "HR-Bench 8K",
    "MME-RealWorld-Lite",
    "MathVista",
    "MathVerse"
  ],
  "models": [
    {
      "name": "Qwen2.5-VL-7B",
      "label": "Qwen2.5 · 7B",
      "rows": [
        [
          "Vanilla",
          75.92,
          68.13,
          62.88,
          38.56,
          64.9,
          38.93
        ],
        [
          "L2V-CoT",
          84.29,
          71.5,
          67.5,
          41.17,
          67.2,
          40.25
        ],
        [
          "Command-V",
          86.91,
          68.75,
          64.63,
          42.05,
          64.1,
          39.06
        ],
        [
          "Viscot-steer",
          93.72,
          73.13,
          66.88,
          43.3,
          65.6,
          42.89
        ]
      ]
    },
    {
      "name": "Qwen3-VL-4B",
      "label": "Qwen3 · 4B",
      "rows": [
        [
          "Vanilla",
          86.39,
          78.13,
          72.75,
          49.66,
          66,
          49.72
        ],
        [
          "L2V-CoT",
          88.48,
          79.75,
          72.5,
          48.2,
          66.3,
          48.17
        ],
        [
          "Command-V",
          89.01,
          78.38,
          72.75,
          49.45,
          66.1,
          50.63
        ],
        [
          "Transport and Merge",
          88.48,
          78.5,
          73.88,
          47.84,
          64.5,
          49.39
        ],
        [
          "Viscot-steer",
          92.67,
          79.38,
          74.75,
          50.7,
          66.9,
          50.69
        ]
      ]
    },
    {
      "name": "InternVL2.5-8B",
      "label": "InternVL2.5 · 8B",
      "rows": [
        [
          "Vanilla",
          69.63,
          36.25,
          36.5,
          44.09,
          58,
          35.03
        ],
        [
          "L2V-CoT",
          70.68,
          37.75,
          37.75,
          45.49,
          60.4,
          34.16
        ],
        [
          "Command-V",
          70.68,
          36.63,
          37.88,
          44.14,
          58.8,
          34.37
        ],
        [
          "Transport and Merge",
          70.68,
          37.63,
          37.38,
          45.23,
          58.7,
          34.09
        ],
        [
          "Viscot-steer",
          72.25,
          50.38,
          49.75,
          46.17,
          61.5,
          35.74
        ]
      ]
    },
    {
      "name": "Qwen2.5-VL-3B",
      "label": "Qwen2.5 · 3B",
      "rows": [
        [
          "Vanilla",
          54.45,
          48.13,
          41.75,
          33.72,
          51.9,
          32.11
        ],
        [
          "L2V-CoT",
          63.35,
          44.5,
          45.63,
          35.64,
          54.3,
          31.93
        ],
        [
          "Command-V",
          57.59,
          49.13,
          43.75,
          33.98,
          52.5,
          32.03
        ],
        [
          "Transport and Merge",
          53.93,
          47.25,
          39.38,
          31.74,
          52.2,
          32.64
        ],
        [
          "Viscot-steer",
          66.49,
          58.25,
          48.75,
          39.71,
          53.9,
          33.07
        ]
      ]
    },
    {
      "name": "Qwen3-VL-32B",
      "label": "Qwen3 · 32B",
      "rows": [
        [
          "Vanilla",
          92.15,
          86.75,
          80.88,
          56.9,
          78.1,
          59.57
        ],
        [
          "L2V-CoT",
          93.72,
          87,
          82.88,
          56.8,
          79.4,
          58.81
        ],
        [
          "Command-V",
          93.72,
          86.75,
          82,
          56.7,
          78.4,
          59.26
        ],
        [
          "Transport and Merge",
          91.1,
          88,
          84,
          57.63,
          78.1,
          59.04
        ],
        [
          "Viscot-steer",
          94.24,
          86.75,
          83.75,
          57.69,
          78.1,
          59.9
        ]
      ]
    }
  ],
  "analyses": [
    {
      "label": "Disentanglement",
      "title": "Separate capabilities transfer better",
      "text": "On Qwen3-VL-4B, the full method reaches 92.67% on V*, compared with 88.48% for a unified visual-CoT vector. Combining grounding and reasoning also gives the best overall score among these ablation variants on MME-RealWorld-Lite and MathVista.",
      "table": {
        "headers": [
          "Variant",
          "V*",
          "MME-RW-Lite",
          "MathVista"
        ],
        "rows": [
          [
            "Vanilla",
            "86.39",
            "49.66",
            "66.0"
          ],
          [
            "Grounding only",
            "86.91",
            "49.08",
            "64.4"
          ],
          [
            "Reasoning only",
            "92.15",
            "50.03",
            "66.3"
          ],
          [
            "Unified vector",
            "88.48",
            "50.44",
            "66.8"
          ],
          [
            "Viscot-steer",
            "92.67",
            "50.70",
            "66.9"
          ]
        ]
      },
      "source": "Main text · Capability disentanglement ablation"
    },
    {
      "label": "Routing",
      "title": "Steer only when the capability is needed",
      "text": "Applying both vectors at every decoding step lowers V* accuracy to 85.34%, below the 86.39% vanilla score. Phase-aware routing reaches 92.67%, showing that stage-irrelevant interventions can undermine transfer.",
      "table": {
        "headers": [
          "Variant",
          "V* overall",
          "Attribute",
          "Spatial"
        ],
        "rows": [
          [
            "Vanilla",
            "86.39",
            "89.57",
            "81.58"
          ],
          [
            "Without routing",
            "85.34",
            "91.30",
            "76.32"
          ],
          [
            "Viscot-steer",
            "92.67",
            "93.91",
            "90.79"
          ]
        ]
      },
      "source": "Main text · Phase-aware routing ablation"
    },
    {
      "label": "Layer choice",
      "title": "Different capabilities prefer different depths",
      "text": "The best setting in the Qwen3-VL-4B layer sweep pairs grounding at layer 9 with reasoning at layer 20. Moving grounding into very late layers substantially reduces accuracy.",
      "image": "assets/figures/layers.png",
      "alt": "Layer sweep heatmap: grounding at layer 9 and reasoning at layer 20 gives the best V* score.",
      "source": "Main text · Steering-layer analysis"
    },
    {
      "label": "Extraction size",
      "title": "A small extraction set already helps",
      "text": "With 100 extraction examples, Qwen3-VL-4B reaches 90.05% on V*, above the 86.39% vanilla score. It reaches 92.67% at 600 examples; larger sets do not yield consistent further gains.",
      "image": "assets/figures/extraction-size.png",
      "alt": "V* accuracy against the number of examples used for capability-vector extraction.",
      "source": "Main text · Extraction-data ablation"
    },
    {
      "label": "Steering strength",
      "title": "Transfer is robust across steering strengths",
      "text": "The InternVL2.5-8B sweep evaluates multiple intervention strengths. The manuscript reports stable improvements across a range of values, with α = 0.5 giving the strongest and most consistent performance across the three evaluated benchmarks.",
      "image": "assets/figures/steering-strength.png",
      "alt": "Steering-strength ablation for InternVL2.5-8B across three benchmarks.",
      "source": "Main text · Steering-strength analysis"
    }
  ],
  "bibtex": "@misc{wang_viscot_steer,\n  title  = {Viscot-steer: Disentangling and Transferring\n            Visual Chain-of-Thought via Activation Steering},\n  author = {Ningning Wang and Beier Zhu and Xingyu Zhu\n            and Kaiyun Yang and Xun Yang},\n  note   = {Manuscript}\n}"
};
