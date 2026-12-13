## Rendering DPI Experiment

### Experimental Setup
- Input: AI Engineering book PDF
- Page: 1
- Color space: RGB
- Data type: uint8
- Resolutions: 72, 150, 300 DPI

### Results

| Metric | 72 DPI | 150 DPI | 300 DPI |
|---|---:|---:|---:|
| Width | 504 | 1050 | 2100 |
| Height | 662 | 1379 | 2757 |
| Memory (MiB) | 0.95 | 4.14 | 16.56 |

### Observations
- Increasing DPI increases image dimensions.
- Doubling DPI approximately quadruples memory consumption.
- 300 DPI provides better readability for small text.
- 150 DPI remains sufficiently readable for initial inspection.

### Preliminary Decision
Use 150 DPI as the initial rendering baseline.

The final DPI selection will be validated through
OCR accuracy evaluation in M3.