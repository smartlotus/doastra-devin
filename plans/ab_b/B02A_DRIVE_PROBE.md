# B02a 的 Kaggle 云端 Drive 探针

当前首片因 Windows 到 Google OAuth 的 TLS 错误停在保存意图之前。B01 已通过私有 GitHub 中转归档。这个独立 CPU 探针验证 Kaggle 云环境是否能用既有项目 Secret 刷新 OAuth 并读写同一私有 B 线目录。

私有草稿 `lotus30/doastra-ab-b-b02a-drive-probe-20261110-001` 已以 QUICK_SAVE 创建为 `144247389 v1`，源代码、隐私、CPU 和互联网设置均已读回。 [Kaggle 草稿](https://www.kaggle.com/code/lotus30/doastra-ab-b-b02a-drive-probe-20261110-001)

1. 打开该草稿的编辑器。在 **Add-ons → Secrets** 勾选现有 `DOASTRA_GDRIVE_OAUTH_JSON`。这是给这个新 Notebook 授权。直接选择已有条目即可。
2. 选择 **Save Version → Save & Run All**。同一源码的 v2 是唯一拟验收的探针。运行上限为 180 秒，使用 CPU。
3. 探针先刷新 OAuth 并核对私有目录及已验收 B01 对象。随后预留一个对象 ID，写入 10,240 字节的合成 tar 并完整读回。紧凑结果名为 `AB_B_DRIVE_PROBE_RESULT.json`。核验 `B02A_KAGGLE_DRIVE_PROBE_PASS`、目录、字节数、SHA-256 和保留 ID。已存在同名探针对象时进入对账。

通过 `kaggle_drive_probe.py observe --project-root .` 核对精确 v2、原 Notebook 源码和紧凑回执。探针通过后还要验证 B02a 完整分片的发布入口。Windows 的 OAuth 与 Drive 一旦恢复，原有私有中转即可直接衔接。 [探针入口](../../research/ab_b/kaggle_drive_probe.py)
