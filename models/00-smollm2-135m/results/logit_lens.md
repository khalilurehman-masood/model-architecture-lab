# Logit lens: `The capital of France is`

Top next-token guess (probability) at each position, if the model stopped at that point.

| stage | after `The` | after `␣capital` | after `␣of` | after `␣France` | after `␣is` | rank of `Paris` (last pos) |
|---|---|---|---|---|---|---|
| embedding | `The` 1.00 | `␣capital` 1.00 | `␣of` 1.00 | `<filename>` 0.99 | `␣is` 1.00 | 1,823 |
| after layer 0 | `␣` 0.95 | `,` 0.55 | `␣my` 0.42 | `-` 0.83 | `␣a` 0.38 | 1,777 |
| after layer 1 | `␣` 0.36 | `,` 0.72 | `␣(` 0.46 | `-` 0.45 | `.` 0.70 | 2,424 |
| after layer 2 | `,` 0.39 | `,` 0.90 | `␣(` 0.68 | `-` 0.47 | `.` 0.54 | 2,829 |
| after layer 3 | `,` 0.40 | `,` 0.95 | `␣(` 0.51 | `␣and` 0.45 | `␣(` 0.29 | 3,027 |
| after layer 4 | `,` 0.40 | `,` 0.85 | `␣(` 0.36 | `-` 0.59 | `␣` 0.33 | 3,073 |
| after layer 5 | `,` 0.40 | `,` 0.75 | `␣(` 0.63 | `-` 0.75 | `␣` 0.33 | 4,222 |
| after layer 6 | `,` 0.41 | `,` 0.58 | `␣(` 0.44 | `-` 0.71 | `␣` 0.73 | 4,685 |
| after layer 7 | `,` 0.42 | `,` 0.69 | `,` 0.67 | `-` 0.56 | `␣` 0.60 | 3,483 |
| after layer 8 | `,` 0.41 | `,` 0.55 | `,` 0.48 | `␣and` 0.37 | `.` 0.56 | 2,601 |
| after layer 9 | `␣` 0.43 | `,` 0.47 | `,` 0.79 | `,` 0.50 | `.` 0.46 | 2,914 |
| after layer 10 | `␣dismant` 0.91 | `,` 0.44 | `␣` 0.44 | `,` 0.78 | `␣` 0.40 | 2,942 |
| after layer 11 | `phthalm` 0.03 | `,` 0.70 | `,` 0.89 | `,` 0.66 | `,` 0.41 | 2,919 |
| after layer 12 | `phthalm` 0.03 | `,` 0.57 | `,` 0.61 | `,` 0.70 | `,` 0.59 | 3,490 |
| after layer 13 | `phthalm` 0.03 | `,` 0.52 | `,` 0.83 | `,` 0.85 | `␣` 0.53 | 2,976 |
| after layer 14 | `phthalm` 0.03 | `,` 0.72 | `,` 0.78 | `,` 0.88 | `␣` 0.78 | 3,171 |
| after layer 15 | `phthalm` 0.03 | `,` 0.65 | `,` 0.48 | `,` 0.94 | `␣` 0.66 | 2,761 |
| after layer 16 | `phthalm` 0.03 | `,` 0.77 | `,` 0.61 | `,` 0.96 | `␣` 0.58 | 2,698 |
| after layer 17 | `phthalm` 0.03 | `,` 0.84 | `␣` 0.70 | `,` 0.98 | `␣` 0.72 | 3,011 |
| after layer 18 | `phthalm` 0.03 | `,` 0.81 | `␣` 0.51 | `,` 0.98 | `␣` 0.72 | 2,820 |
| after layer 19 | `phthalm` 0.03 | `,` 0.58 | `␣` 0.89 | `,` 0.93 | `␣` 0.97 | 3,118 |
| after layer 20 | `phthalm` 0.03 | `,` 0.71 | `␣` 0.77 | `,` 0.93 | `␣` 0.89 | 3,101 |
| after layer 21 | `phthalm` 0.03 | `,` 0.77 | `␣` 0.65 | `,` 0.96 | `␣` 0.89 | 2,993 |
| after layer 22 | `phthalm` 0.03 | `,` 0.52 | `␣` 0.27 | `,` 0.95 | `␣` 0.64 | 2,740 |
| after layer 23 | `phthalm` 0.03 | `␣of` 0.72 | `␣the` 0.32 | `,` 0.97 | `␣` 0.43 | 526 |
| after layer 24 | `phthalm` 0.03 | `␣of` 0.85 | `␣the` 0.87 | `,` 0.96 | `␣` 0.39 | 233 |
| after layer 25 | `phthalm` 0.03 | `␣of` 0.96 | `␣the` 0.90 | `,` 0.93 | `␣` 0.56 | 240 |
| after layer 26 | `phthalm` 0.03 | `␣of` 0.96 | `␣the` 0.83 | `,` 0.93 | `␣the` 0.49 | 163 |
| after layer 27 | `phthalm` 0.03 | `␣of` 0.98 | `␣the` 0.85 | `␣is` 0.56 | `␣the` 0.72 | 119 |
| after layer 28 | `]//` 0.03 | `␣of` 0.66 | `␣the` 0.48 | `␣is` 0.62 | `␣the` 0.44 | 31 |
| layer 29 = output | `␣first` 0.02 | `␣of` 0.44 | `␣the` 0.29 | `␣is` 0.32 | `␣the` 0.26 | 2 |
