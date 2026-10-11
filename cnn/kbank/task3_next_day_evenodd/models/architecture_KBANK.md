# โครงสร้าง CNN (KBANK Task 3)

### CNN-candle (input 1 x 64 x 64) — 4,593 parameters

| Layer | Output (C x H x W) | Params | คำนวณ |
|---|---|---:|---|
| Input | 1 x 64 x 64 | 0 |  |
| Conv1 3x3, P=1, S=1 | 8 x 64 x 64 | 80 | H: (64-3+2x1)/1+1 = 64 · params: 8x(1x3x3+1) = 80 |
| ReLU | 8 x 64 x 64 | 0 | max(0, z) |
| MaxPool 2x2, S=2 | 8 x 32 x 32 | 0 | H: floor((64-2)/2)+1 = 32 |
| Conv2 3x3, P=1, S=1 | 16 x 32 x 32 | 1,168 | H: (32-3+2x1)/1+1 = 32 · params: 16x(8x3x3+1) = 1168 |
| ReLU | 16 x 32 x 32 | 0 | max(0, z) |
| MaxPool 2x2, S=2 | 16 x 16 x 16 | 0 | H: floor((32-2)/2)+1 = 16 |
| Conv3 3x3, P=1, S=1 | 16 x 16 x 16 | 2,320 | H: (16-3+2x1)/1+1 = 16 · params: 16x(16x3x3+1) = 2320 |
| ReLU | 16 x 16 x 16 | 0 | max(0, z) |
| MaxPool 2x2, S=2 | 16 x 8 x 8 | 0 | H: floor((16-2)/2)+1 = 8 |
| Flatten | 1024 | 0 | 16x8x8 |
| Dropout 0.3 | 1024 | 0 | ปิด neuron แบบสุ่มตอนฝึก กัน overfitting |
| Fully-Connected | 1 | 1,025 | 1024x1 + 1 bias |
| **รวม** | | **4,593** | ตรวจกับ PyTorch แล้วตรงกัน |

### CNN-stft (input 1 x 17 x 25) — 3,665 parameters

| Layer | Output (C x H x W) | Params | คำนวณ |
|---|---|---:|---|
| Input | 1 x 17 x 25 | 0 |  |
| Conv1 3x3, P=1, S=1 | 8 x 17 x 25 | 80 | H: (17-3+2x1)/1+1 = 17 · params: 8x(1x3x3+1) = 80 |
| ReLU | 8 x 17 x 25 | 0 | max(0, z) |
| MaxPool 2x2, S=2 | 8 x 8 x 12 | 0 | H: floor((17-2)/2)+1 = 8 |
| Conv2 3x3, P=1, S=1 | 16 x 8 x 12 | 1,168 | H: (8-3+2x1)/1+1 = 8 · params: 16x(8x3x3+1) = 1168 |
| ReLU | 16 x 8 x 12 | 0 | max(0, z) |
| MaxPool 2x2, S=2 | 16 x 4 x 6 | 0 | H: floor((8-2)/2)+1 = 4 |
| Conv3 3x3, P=1, S=1 | 16 x 4 x 6 | 2,320 | H: (4-3+2x1)/1+1 = 4 · params: 16x(16x3x3+1) = 2320 |
| ReLU | 16 x 4 x 6 | 0 | max(0, z) |
| MaxPool 2x2, S=2 | 16 x 2 x 3 | 0 | H: floor((4-2)/2)+1 = 2 |
| Flatten | 96 | 0 | 16x2x3 |
| Dropout 0.3 | 96 | 0 | ปิด neuron แบบสุ่มตอนฝึก กัน overfitting |
| Fully-Connected | 1 | 97 | 96x1 + 1 bias |
| **รวม** | | **3,665** | ตรวจกับ PyTorch แล้วตรงกัน |

### CNN-cwt (input 1 x 32 x 64) — 4,081 parameters

| Layer | Output (C x H x W) | Params | คำนวณ |
|---|---|---:|---|
| Input | 1 x 32 x 64 | 0 |  |
| Conv1 3x3, P=1, S=1 | 8 x 32 x 64 | 80 | H: (32-3+2x1)/1+1 = 32 · params: 8x(1x3x3+1) = 80 |
| ReLU | 8 x 32 x 64 | 0 | max(0, z) |
| MaxPool 2x2, S=2 | 8 x 16 x 32 | 0 | H: floor((32-2)/2)+1 = 16 |
| Conv2 3x3, P=1, S=1 | 16 x 16 x 32 | 1,168 | H: (16-3+2x1)/1+1 = 16 · params: 16x(8x3x3+1) = 1168 |
| ReLU | 16 x 16 x 32 | 0 | max(0, z) |
| MaxPool 2x2, S=2 | 16 x 8 x 16 | 0 | H: floor((16-2)/2)+1 = 8 |
| Conv3 3x3, P=1, S=1 | 16 x 8 x 16 | 2,320 | H: (8-3+2x1)/1+1 = 8 · params: 16x(16x3x3+1) = 2320 |
| ReLU | 16 x 8 x 16 | 0 | max(0, z) |
| MaxPool 2x2, S=2 | 16 x 4 x 8 | 0 | H: floor((8-2)/2)+1 = 4 |
| Flatten | 512 | 0 | 16x4x8 |
| Dropout 0.3 | 512 | 0 | ปิด neuron แบบสุ่มตอนฝึก กัน overfitting |
| Fully-Connected | 1 | 513 | 512x1 + 1 bias |
| **รวม** | | **4,081** | ตรวจกับ PyTorch แล้วตรงกัน |

### CNN-gaf (input 1 x 64 x 64) — 4,593 parameters

| Layer | Output (C x H x W) | Params | คำนวณ |
|---|---|---:|---|
| Input | 1 x 64 x 64 | 0 |  |
| Conv1 3x3, P=1, S=1 | 8 x 64 x 64 | 80 | H: (64-3+2x1)/1+1 = 64 · params: 8x(1x3x3+1) = 80 |
| ReLU | 8 x 64 x 64 | 0 | max(0, z) |
| MaxPool 2x2, S=2 | 8 x 32 x 32 | 0 | H: floor((64-2)/2)+1 = 32 |
| Conv2 3x3, P=1, S=1 | 16 x 32 x 32 | 1,168 | H: (32-3+2x1)/1+1 = 32 · params: 16x(8x3x3+1) = 1168 |
| ReLU | 16 x 32 x 32 | 0 | max(0, z) |
| MaxPool 2x2, S=2 | 16 x 16 x 16 | 0 | H: floor((32-2)/2)+1 = 16 |
| Conv3 3x3, P=1, S=1 | 16 x 16 x 16 | 2,320 | H: (16-3+2x1)/1+1 = 16 · params: 16x(16x3x3+1) = 2320 |
| ReLU | 16 x 16 x 16 | 0 | max(0, z) |
| MaxPool 2x2, S=2 | 16 x 8 x 8 | 0 | H: floor((16-2)/2)+1 = 8 |
| Flatten | 1024 | 0 | 16x8x8 |
| Dropout 0.3 | 1024 | 0 | ปิด neuron แบบสุ่มตอนฝึก กัน overfitting |
| Fully-Connected | 1 | 1,025 | 1024x1 + 1 bias |
| **รวม** | | **4,593** | ตรวจกับ PyTorch แล้วตรงกัน |
