# CLI 与服务边界

官方资料核对日期：2026-10-20。命令可能变化，执行时以已安装版本帮助和项目入口的实际限制为准。

- [官方 Google Colab CLI](https://github.com/googlecolab/google-colab-cli)：分配运行时、执行代码、文件传输、Drive挂载、用量查询和释放；当前官方支持 Linux/macOS，Windows侧复用项目 Ubuntu WSL。
- [Google 官方 CLI 介绍](https://developers.googleblog.com/introducing-the-google-colab-cli/)：面向终端/AI agent的远程计算能力；这是可行性依据，不能证明本项目自动化已通过。
- [Colab FAQ](https://research.google.com/colaboratory/faq.html)：资源/运行时限动态变化，GPU不保证；Drive有空间、操作与带宽限制，挂载可能需用户同意；Drive大容量不增加VM临时盘。

## 命令形状

以下是原生官方 CLI 的参考，不是可以绕过项目范围限制的启动指令。先用 `colab --help` 和子命令帮助确认选项；例子中的 `${SESSION}` 等是待绑定的 shell 变量，不是已登记机器。

```bash
colab sessions
colab usage
colab status -s "${SESSION}"
colab new -s "${SESSION}" --gpu "${GPU}"
colab drivemount -s "${SESSION}"
colab upload -s "${SESSION}" "${LOCAL_BUNDLE}" "${REMOTE_BUNDLE}"
colab exec -s "${SESSION}" -f "${LOCAL_LAUNCH_SCRIPT}"
colab download -s "${SESSION}" "${REMOTE_RESULT}" "${LOCAL_RESULT}"
colab stop -s "${SESSION}"
```

项目中有多个具名CPU封装和历史B1 T4入口；以当前代码的check_scope、原owner合同及实际清单为准，不能从历史别名猜测机器仍活跃，也不能换用原生CLI绕过GPU/预算范围拒绝。`colab run` 的选用前提仍是验证Drive完整提交先于释放，不默认替换现有执行器。

训练时间、GPU速度提升和 CU/小时均实测；账户总用量不是某台VM单独费率，不把一次短更新外推为正式预算。不能承诺任何特定GPU随时可用。无需购买新套餐或启用其他云厂商来完成本 skill 文档。

首次登录或新运行时的 Drive 同意可能需要真人操作；既有授权可复用时正常复用，不能伪造点击同意。凭据、会话历史和日志可能含敏感值，只在既有被忽略的私有位置存放。

## 只读观察和有界重试

先查询服务端sessions，以真实endpoint去重；本地alias只是绑定。需要当前数量/余额时刷新实际清单和usage，报告采样时间；其他owner的最近收据可作证据索引，不能代替当前库存。短时间内的既有成功采样可复用，需注明时间；活动owner或监控已完成的同次查询不再重复。

使用现有HTTP文件读取/Contents接口获取状态，先确认没有内核执行副作用。DNS/404/别名消失先检查相同endpoint，可在冻结观察重试次数和超时内使用已验证的备用只读路径；活动内核不插入前台命令。错误输出对token、授权URL和凭据脱敏，不把完整代理URL复制进报告。观察失败、worker失败和服务器确已不在库存分别记录，具体对账见 [准备与生命周期](preflight-and-lifecycle.md)。

部署第一次读回时，验证 Jupyter Contents 相对路径与内核文件绝对路径的对应关系。两者根目录可能不同。先查同一端点已写入的标记或终态。在同一运行时找到完整终态后，修正只读路径并继续核对原归档，避免重放科学工作。输入迁移保留原加载器匹配的文件名。多个角色需要同名文件时分别存入不同目录，以成员和归档哈希区分。

Contents 整包上传偶发失败时，可把已冻结的普通执行包拆成有界片段。内核逐段验哈希，再按顺序拼接并核对原整包 SHA-256，成功后才启动工作进程。确认前一端点已释放、且从未启动工作进程时，可按原合同剩余租期做一次有界运输修复。保留失败收据并计入前一端点实际占用时间。

CLI的执行超时只是本地控制/传输上限，不证明远端计算已退出；不要据此重新exec、换VM或清锁。官方命令和本地封装的真实生命周期应分别验收。释放收据同时记录endpoint、请求/返回/服务端回查时间，未确认则为RELEASE_UNKNOWN，不能凭关闭网页判断停止计费。
