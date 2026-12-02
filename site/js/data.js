/* Results, transcribed from the committed *_results/ folders and README.
   Class arrays follow config.py order:
   Trees, Lush Bushes, Dry Grass, Dry Bushes, Ground Clutter, Flowers, Logs, Rocks, Landscape, Sky
   null = not available / class absent from the split. */
window.DATA = {
  classes: [
    { name: 'Trees',          code: 'TR', id: 100,   rgb: [34, 139, 34] },
    { name: 'Lush Bushes',    code: 'LB', id: 200,   rgb: [0, 255, 0] },
    { name: 'Dry Grass',      code: 'DG', id: 300,   rgb: [210, 180, 140] },
    { name: 'Dry Bushes',     code: 'DB', id: 500,   rgb: [139, 90, 43] },
    { name: 'Ground Clutter', code: 'GC', id: 550,   rgb: [128, 128, 0],   absent: true },
    { name: 'Flowers',        code: 'FL', id: 600,   rgb: [255, 0, 255],   absent: true },
    { name: 'Logs',           code: 'LG', id: 700,   rgb: [139, 69, 19],   absent: true },
    { name: 'Rocks',          code: 'RK', id: 800,   rgb: [128, 128, 128] },
    { name: 'Landscape',      code: 'LS', id: 7100,  rgb: [200, 162, 200] },
    { name: 'Sky',            code: 'SK', id: 10000, rgb: [135, 206, 235] }
  ],
  // display order: by share of test pixels, absent classes last
  order: [9, 8, 7, 2, 3, 0, 1, 4, 5, 6],

  milestones: [
    {
      key: 'm1', label: 'M1', name: 'Baseline',
      desc: 'DINOv2-S/14 + ConvNeXt head · CE · no aug · 10 ep',
      val: 0.2968, testPresent: null, testAll: 0.2232, acc: null,
      valClass: null,
      testClass: [0.0575, 0.0103, 0.1499, 0.0624, null, null, null, 0.2195, 0.4987, 0.9186]
    },
    {
      key: 'm2', label: 'M2', name: 'Advanced',
      desc: 'DINOv2-B/14 + Rein + DPT · CE + Dice · aug · EMA · 50 ep',
      val: 0.6507, testPresent: 0.4281, testAll: 0.2997, acc: 0.6799,
      valClass: [0.8629, 0.6986, 0.6950, 0.4944, 0.3676, 0.6655, 0.5510, 0.5003, 0.6860, 0.9854],
      testClass: [0.4114, 0.0003, 0.4658, 0.3884, null, null, null, 0.0795, 0.6762, 0.9754]
    },
    {
      key: 'm3', label: 'M3', name: 'DINOv3-L', record: true,
      desc: 'DINOv3-L/16 + Rein + DPT · + Lovász + consistency · 576×1024 · 100 ep',
      val: 0.6956, testPresent: 0.4516, testAll: 0.3161, acc: 0.6988,
      valClass: [0.8877, 0.7343, 0.7133, 0.5297, 0.4364, 0.7109, 0.6484, 0.5913, 0.7169, 0.9875],
      testClass: [0.4591, 0.0005, 0.4896, 0.4594, null, null, null, 0.0573, 0.7155, 0.9797]
    },
    {
      key: 'm4', label: 'M4', name: 'DG recipe', negative: true,
      desc: 'M3 + PASTA + Rocks copy-paste + decoder dropout · 100 ep',
      val: 0.6676, testPresent: 0.4465, testAll: 0.3125, acc: 0.7004,
      valClass: [0.8779, 0.7044, 0.6948, 0.5104, 0.3917, 0.6627, 0.6132, 0.5376, 0.6966, 0.9869],
      testClass: [0.4196, 0.0017, 0.4807, 0.4921, null, null, null, 0.0632, 0.6887, 0.9792]
    }
  ],

  // M3 test confusion matrix, row-normalised (rows = GT, cols = prediction), from
  // dinov3_results/test/confusion_matrix.png. Only classes present in env B have rows.
  confusion: {
    0: [0.53, 0.28, 0.03, 0.00, 0.00, 0.00, 0.00, 0.00, 0.01, 0.15],
    1: [0.25, 0.22, 0.14, 0.00, 0.00, 0.00, 0.00, 0.00, 0.03, 0.37],
    2: [0.00, 0.01, 0.76, 0.01, 0.03, 0.00, 0.00, 0.01, 0.17, 0.00],
    3: [0.00, 0.10, 0.21, 0.59, 0.01, 0.00, 0.00, 0.00, 0.08, 0.00],
    7: [0.00, 0.00, 0.21, 0.01, 0.53, 0.00, 0.00, 0.06, 0.19, 0.00],
    8: [0.00, 0.00, 0.12, 0.01, 0.04, 0.00, 0.00, 0.00, 0.83, 0.00],
    9: [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 1.00]
  },

  arch: {
    input: {
      t: 'RGB image · 576 × 1024',
      p: 'The 960 × 540 frames are resized to 576 × 1024, a multiple of the 16-pixel patch. Training adds wide scale-jitter, photometric, weather and occlusion augmentation; testing averages horizontal flips and multiple scales.',
      k: [['Source', '960 × 540 RGB'], ['Model input', '576 × 1024'], ['TTA', 'h-flip + multi-scale']]
    },
    backbone: {
      t: 'DINOv3 ViT-L/16 · frozen',
      p: 'A self-supervised vision transformer (large, with registers, 16-pixel patches). It is never updated, so it cannot overfit environment A, and its domain-general features stay intact. Four intermediate layers are tapped for multi-scale tokens.',
      k: [['Parameters', '333M (frozen)'], ['Patch', '16 px'], ['Tapped layers', '4']]
    },
    rein: {
      t: 'Rein adapters · trainable',
      p: 'Parameter-efficient refinement: a set of learnable tokens per tapped layer adjusts the frozen features toward the off-road label space without touching the backbone weights (Rein, CVPR 2024).',
      k: [['Tokens / layer', '100'], ['Backbone weights', 'untouched'], ['Role', 'domain-aware refinement']]
    },
    dpt: {
      t: 'DPT decoder · trainable',
      p: 'Reassembles the four token maps into a feature pyramid, fuses them RefineNet-style from coarse to fine, and upsamples to full resolution for dense per-pixel logits.',
      k: [['Scales', '4'], ['Fusion', 'RefineNet-style'], ['Trainable total', '≈ 30.5M with adapters']]
    },
    out: {
      t: 'Class mask · 10 classes',
      p: 'Per-pixel logits over the 10 classes; the argmax gives the mask. Evaluation accumulates one confusion matrix over the whole test set and reports IoU per class.',
      k: [['Classes', '10'], ['Primary metric', 'present-class mIoU'], ['Also reported', 'all-class mIoU, Dice, pixel acc.']]
    }
  }
};
