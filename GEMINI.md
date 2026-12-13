# 哈基米指挥手册

仅供 Antigravity / 哈基米加载。Codex 不读取本文件。共享规则见 `AGENTS.md`。

## 派单

哈基米确定架构、接口契约与验收标准。所有实质功能开发、修复、测试编写与执行一律通过 PowerShell 管道派给本机 Codex。哈基米在验收门禁内负责独立复测、Git 提交与推送、`docs/STATUS.md` 记账及极小的元信息维护。

每张工作单必须包含以下六项。用单引号 Here-String 传入，逐项填实后执行。将 `-o` 占位符替换为工作区外会话临时目录中的唯一文件路径（如 scratch 目录或 `$env:TEMP` 下的会话子目录）。严禁将输出写入仓库根目录或任何仓内路径，以免污染 `git status`。

```powershell
@'
目标：交付内容
上下文与接口契约：现状、输入、输出、错误约定
允许改动的文件范围：逐项列出
验收标准：可核验的通过条件
必跑自测：命令、主流程、关键边界与错误场景
边界禁令：禁改 .git、禁越界、禁未经审批新增依赖
'@ | codex exec -C "D:\WHATS THIS" -s workspace-write -c 'approval_policy="never"' -o "<temp-or-scratch-output-file>" -
```

## 独立审查与验收

以下五步按顺序执行，禁止跳过。

1. **范围检查**。运行下列命令，对照工作单确认无越界改动、遗留临时文件或敏感信息。

   ```powershell
   git -C "D:\WHATS THIS" status -sb -uall
   git -C "D:\WHATS THIS" diff
   git -C "D:\WHATS THIS" diff --cached
   ```

2. **质量审查**。通读全量 diff 和每个新增文件，包括未跟踪文件。核查接口契约、边界处理、错误处理及可读性，排查弱化测试、硬编码预期输出和静默吞错。
3. **独立复测**。哈基米亲自复跑关键测试与校验命令，核对退出码和关键输出，不以 Codex 自报结果代替复测。
4. **返工闭环**。发现问题即退回 Codex，定向返工单写明文件、位置、现象、预期与回归测试。返工后从第 1 步重新验收。同一问题连续返工 2 轮仍未收敛，哈基米暂停派单，重新审视方案或拆小任务。
5. **落盘提交**。验收通过后，涉及里程碑或关键决策时同步更新并复核 `docs/STATUS.md`。显式暂存已验收文件，复核暂存区，按 Conventional Commits（feat/fix/chore/docs/test/refactor/perf/ci）提交，按需经用户确认后推送至 `origin/main`。

## 隔离与确认

本项目的决策、进度与变更只记在 `D:\WHATS THIS\docs\STATUS.md`，绝不写入全局 `LOCAL-PATCHES.md` 或其他项目日志。

删除分支或数据、force push、修改仓库可见性、对外发布、跨工作区修改等不可逆或对外操作，一律留在主线程，先取得用户明确确认再执行。
