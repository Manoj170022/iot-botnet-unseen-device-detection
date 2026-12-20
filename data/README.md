# Dataset: N-BaIoT

The data is **not** included in this repository (≈ 2 GB). Get it from one of these sources:

| Source | Link | Layout |
|---|---|---|
| Kaggle (easiest) | https://www.kaggle.com/datasets/mkashifn/nbaiot-dataset | flat files: `1.benign.csv`, `1.gafgyt.combo.csv`, `1.mirai.ack.csv`, … |
| UCI ML Repository | https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot | one folder per device, attacks in `.rar` archives (extract them) |

**On Kaggle**, add `mkashifn/nbaiot-dataset` as notebook input. The notebook finds it automatically.

**Locally**, put the CSV files in `data/nbaiot/` (either layout works). The notebook searches `data/` automatically, or you can set `CFG["data_dir"]`.

Device numbering used throughout the project:

| ID | Device | Type | Mirai data |
|---|---|---|---|
| 1 | Danmini_Doorbell | doorbell | yes |
| 2 | Ecobee_Thermostat | thermostat | yes |
| 3 | Ennio_Doorbell | doorbell | **no** |
| 4 | Philips_B120N10_Baby_Monitor | baby monitor | yes |
| 5 | Provision_PT_737E_Security_Camera | security camera | yes |
| 6 | Provision_PT_838_Security_Camera | security camera | yes |
| 7 | Samsung_SNH_1011_N_Webcam | webcam | **no** |
| 8 | SimpleHome_XCS7_1002_WHT_Security_Camera | security camera | yes |
| 9 | SimpleHome_XCS7_1003_WHT_Security_Camera | security camera | yes |

Citation: Meidan, Y. et al. (2018). N-BaIoT—Network-Based Detection of IoT Botnet Attacks Using Deep Autoencoders. *IEEE Pervasive Computing*, 17(3), 12–22. Licence: CC BY 4.0.
