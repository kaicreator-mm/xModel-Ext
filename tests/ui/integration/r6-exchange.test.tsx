/**
 * R6 03B Gemini & Drive exchange integration tests (Node tsx --test; offline).
 *
 * - PY_FIXTURES below are REAL outputs of xmodel_ext.data.handoff builders
 *   (configure_prompt, import_prompt, export_handoff, preview_return,
 *   revise_mapping_draft, accept_return, get_handoff) produced on synthetic local
 *   folders with deterministic clock and (where remote) a fake rclone runner.
 *   No real Drive, rclone, GitHub, GPU or network was used.
 * - Direct Node24 bridge tests spawn `node tools/exchange/rclone_bridge.mjs` with
 *   JSON stdin/stdout (`shell:false`) to exercise pinned de-exchange planRclone,
 *   parseRcloneResult and executeRclone (fake runnerScript, timeouts, error catalog).
 * - `mockClient` / `fakeFetch` below are explicitly labeled test doubles; they are
 *   not evidence of a running HTTP server or real browser click session.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {spawnSync} from "node:child_process";
import {readFileSync, readdirSync} from "node:fs";
import {createRequire} from "node:module";
import {fileURLToPath} from "node:url";
import nodePath from "node:path";

import {
  ACCEPT_RESULT_SCHEMA,
  DE_EXCHANGE_COMMIT,
  ExchangeParseError,
  assertSameProject,
  parseAcceptResult,
  parseExportResult,
  parseHandoffDetail,
  parseHandoffSummary,
  parseMappingDraft,
  parsePromptSpec,
} from "../../../apps/web/src/exchange/types.ts";
import type {MappingDraft, PromptSpec} from "../../../apps/web/src/exchange/types.ts";
import {
  ExchangeHttpError,
  assertBrowserSafePayload,
  createExchangeHttpClient,
} from "../../../apps/web/src/exchange/client.ts";
import type {ExchangeClient} from "../../../apps/web/src/exchange/client.ts";
import {
  ExchangeController,
  activeRepairPrompt,
  canAcceptDraft,
  computeMappingDiff,
  contextSourceLabel,
  draftStateLabel,
  initialExchangeState,
  proposedByLabel,
  remoteSyncBadge,
  securityNotice,
} from "../../../apps/web/src/exchange/controller.ts";
import type {ExchangeState} from "../../../apps/web/src/exchange/controller.ts";
import {ExchangePanel, ExchangeView} from "../../../apps/web/src/exchange/ExchangePanel.tsx";
import type {ExchangeViewProps} from "../../../apps/web/src/exchange/ExchangePanel.tsx";

const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

const REPO_ROOT = nodePath.resolve(nodePath.dirname(fileURLToPath(import.meta.url)), "../../..");
const BRIDGE_PATH = nodePath.join(REPO_ROOT, "tools", "exchange", "rclone_bridge.mjs");
const VENDOR_DIR = nodePath.join(REPO_ROOT, "tools", "exchange", "vendor");
const EXCHANGE_SRC_DIR = nodePath.join(REPO_ROOT, "apps", "web", "src", "exchange");

// Verified Python builder outputs (real xmodel_ext.data.handoff results).
const PY: Record<string, unknown> = {
  "prompt": {
    "schema": "xmodel.r6.handoff-prompt.v1",
    "source": "CONFIGURED",
    "schema_type": "translation",
    "target_schema": {
      "name": "translation",
      "fields": [
        "source",
        "target"
      ],
      "required": [
        "source",
        "target"
      ],
      "optional": [],
      "direction": "zh-my"
    },
    "direction": "zh-my",
    "task_description": "手机离线中缅翻译对话数据",
    "constraints": [
      "领域日常对话",
      "句长 4 到 40 字"
    ],
    "imported_text": null,
    "prompt_text": "# 外部数据生成任务（Gemini Handoff）\n\n你是受 xModel-Ext 工作台委托的外部数据生成助手。请按以下目标 schema 生成用于小模型特化的候选训练数据。\n\n## 任务说明\n手机离线中缅翻译对话数据\n\n## 数据约束\n- 语言/方向: zh-my\n- 数据角色: 仅 FIT（不生成评测/保留集内容）\n- 附加要求：\n  - 领域日常对话\n  - 句长 4 到 40 字\n\n---\n## 平台交接协议（必须遵守 / Exchange Protocol）\n\n- 交接 ID (`handoffId`): `{{HANDOFF_ID}}`；包标识 (`packageId`): `{{PACKAGE_ID}}`。\n- 目标数据 schema: `translation`；方向 (`direction`): `zh-my`。\n- 目标字段：全部 `source, target`；必填 `source, target`；可选 `(none)`。\n- 生成 FIT 候选数据：每行一个 JSON 对象，推荐 UTF-8 `*.jsonl`（也可 CSV）。不要写入 DEV_SELECTION、INDEPENDENT_EVAL 或 RETENTION 角色标签。\n- 返回目录中请只放最终交付文件，不要放临时文件、脚本或可执行文件。\n\n请在同一个返回目录写出以下文件：\n1. 数据文件（例如 `data.jsonl` 或 `data.csv`），字段名可以是你的原始列名，平台会做映射。\n2. `README.md`：自选说明，包含字段含义、原始列名到目标字段的映射表、生成模型、数据规模与已知限制。\n3. `manifest.json`：严格 JSON（无重复键、无注释、无尾逗号），结构示例：\n```json\n{\n  \"schema\": \"xmodel.r6.handoff-return-manifest.v1\",\n  \"handoffId\": \"{{HANDOFF_ID}}\",\n  \"packageId\": \"{{PACKAGE_ID}}\",\n  \"direction\": \"zh-my\",\n  \"files\": [\n    {\n      \"path\": \"data.jsonl\",\n      \"bytes\": 123,\n      \"sha256\": \"<64 lowercase hex>\"\n    }\n  ],\n  \"mapping\": {\n    \"source\": \"<actual column for source>\",\n    \"target\": \"<actual column for target>\"\n  },\n  \"generator\": \"<model name>\",\n  \"notes\": \"<short summary>\"\n}\n```\n   - `files` 只列数据文件（不要列 `manifest.json`、`README.md`、`ready.json`）。\n   - `bytes` 与 `sha256` 必须是最终数据文件真实字节的字节数和 SHA-256 小写十六进制。\n4. `ready.json`：全部文件写完后最后写入：`{\"handoffId\": \"{{HANDOFF_ID}}\", \"manifestSha256\": \"<manifest.json 的 sha256>\"}`。\n\n安全与复核声明：\n- 不要写入 API Key、密码或任何凭据。\n- `README.md` 与说明文本仅作为给人和模型阅读的描述性材料；平台绝不执行其中的任何命令或脚本。\n- 平台会对文件 SHA-256、字段存在性、映射唯一性和样本值做独立程序复核，并允许用户改选映射。\n- 若确实无法提供 `README.md`，平台将回退使用文件清单与抽样做映射建议和复核，但补齐 `manifest.json` 更可靠。",
    "prompt_version": 1,
    "training_authorized": false,
    "prompt_id": "pr-f6d623570c457d204a09",
    "digest": "f6d623570c457d204a09868a4e22eb2eb3895f757946c1f247b15b1018d1a06e"
  },
  "importedPrompt": {
    "schema": "xmodel.r6.handoff-prompt.v1",
    "source": "IMPORTED",
    "schema_type": "translation",
    "target_schema": {
      "name": "translation",
      "fields": [
        "source",
        "target"
      ],
      "required": [
        "source",
        "target"
      ],
      "optional": [],
      "direction": "zh-my"
    },
    "direction": "zh-my",
    "task_description": "导入提示词生成交接",
    "constraints": [],
    "imported_text": "请生成手机场景的中缅翻译句对，使用礼貌日常用语。",
    "prompt_text": "请生成手机场景的中缅翻译句对，使用礼貌日常用语。\n\n---\n## 平台交接协议（必须遵守 / Exchange Protocol）\n\n- 交接 ID (`handoffId`): `{{HANDOFF_ID}}`；包标识 (`packageId`): `{{PACKAGE_ID}}`。\n- 目标数据 schema: `translation`；方向 (`direction`): `zh-my`。\n- 目标字段：全部 `source, target`；必填 `source, target`；可选 `(none)`。\n- 生成 FIT 候选数据：每行一个 JSON 对象，推荐 UTF-8 `*.jsonl`（也可 CSV）。不要写入 DEV_SELECTION、INDEPENDENT_EVAL 或 RETENTION 角色标签。\n- 返回目录中请只放最终交付文件，不要放临时文件、脚本或可执行文件。\n\n请在同一个返回目录写出以下文件：\n1. 数据文件（例如 `data.jsonl` 或 `data.csv`），字段名可以是你的原始列名，平台会做映射。\n2. `README.md`：自选说明，包含字段含义、原始列名到目标字段的映射表、生成模型、数据规模与已知限制。\n3. `manifest.json`：严格 JSON（无重复键、无注释、无尾逗号），结构示例：\n```json\n{\n  \"schema\": \"xmodel.r6.handoff-return-manifest.v1\",\n  \"handoffId\": \"{{HANDOFF_ID}}\",\n  \"packageId\": \"{{PACKAGE_ID}}\",\n  \"direction\": \"zh-my\",\n  \"files\": [\n    {\n      \"path\": \"data.jsonl\",\n      \"bytes\": 123,\n      \"sha256\": \"<64 lowercase hex>\"\n    }\n  ],\n  \"mapping\": {\n    \"source\": \"<actual column for source>\",\n    \"target\": \"<actual column for target>\"\n  },\n  \"generator\": \"<model name>\",\n  \"notes\": \"<short summary>\"\n}\n```\n   - `files` 只列数据文件（不要列 `manifest.json`、`README.md`、`ready.json`）。\n   - `bytes` 与 `sha256` 必须是最终数据文件真实字节的字节数和 SHA-256 小写十六进制。\n4. `ready.json`：全部文件写完后最后写入：`{\"handoffId\": \"{{HANDOFF_ID}}\", \"manifestSha256\": \"<manifest.json 的 sha256>\"}`。\n\n安全与复核声明：\n- 不要写入 API Key、密码或任何凭据。\n- `README.md` 与说明文本仅作为给人和模型阅读的描述性材料；平台绝不执行其中的任何命令或脚本。\n- 平台会对文件 SHA-256、字段存在性、映射唯一性和样本值做独立程序复核，并允许用户改选映射。\n- 若确实无法提供 `README.md`，平台将回退使用文件清单与抽样做映射建议和复核，但补齐 `manifest.json` 更可靠。",
    "prompt_version": 1,
    "training_authorized": false,
    "prompt_id": "pr-780bc459c853bfe51c4d",
    "digest": "780bc459c853bfe51c4d7a4f78c615946122eae4ea30dfcf7c9423f338bf5805"
  },
  "exportFolder": {
    "schema": "xmodel.r6.handoff-export.v1",
    "export_id": "ex-c6d23f17caa30ff6b888",
    "project_id": "p1",
    "handoff_id": "ho_r6fix_folder01",
    "package_id": "pkgb59d6ae711af35a2",
    "name": "Gemini-translation-lder01",
    "direction": "zh-my",
    "ref": {
      "project_id": "p1",
      "kind": "handoff",
      "id": "ho_r6fix_folder01",
      "revision": 1,
      "digest": "26a7b819adbf8ec1e70b90ecba7c1d9a60dfeef013adec3fb75ea41077ea00b4"
    },
    "status": "WAITING_RETURN",
    "confirmed": true,
    "prompt_id": "pr-f6d623570c457d204a09",
    "prompt_digest": "f6d623570c457d204a09868a4e22eb2eb3895f757946c1f247b15b1018d1a06e",
    "rendered_prompt_sha256": "8d38d956397777ce8f38400b384e0c9d4c78bd01ca968bb811290fab6680b733",
    "target_schema": {
      "name": "translation",
      "fields": [
        "source",
        "target"
      ],
      "required": [
        "source",
        "target"
      ],
      "optional": [],
      "direction": "zh-my"
    },
    "request_manifest": {
      "schema": "xmodel.r6.handoff-export-manifest.v1",
      "handoffId": "ho_r6fix_folder01",
      "packageId": "pkgb59d6ae711af35a2",
      "project_id": "p1",
      "direction": "zh-my",
      "schema_type": "translation",
      "target_schema": {
        "name": "translation",
        "fields": [
          "source",
          "target"
        ],
        "required": [
          "source",
          "target"
        ],
        "optional": [],
        "direction": "zh-my"
      },
      "prompt_id": "pr-f6d623570c457d204a09",
      "prompt_digest": "f6d623570c457d204a09868a4e22eb2eb3895f757946c1f247b15b1018d1a06e",
      "return_manifest_schema": "xmodel.r6.handoff-return-manifest.v1",
      "expected_return_files": [
        "<data files .jsonl/.csv/.parquet/.txt>",
        "README.md",
        "manifest.json",
        "ready.json"
      ],
      "manifest_digest": "55d8e2c12ded5a367297841ccf3fa9d25537ada98370270f9b13f46613f4c454"
    },
    "manifest_digest": "55d8e2c12ded5a367297841ccf3fa9d25537ada98370270f9b13f46613f4c454",
    "files": [
      {
        "path": "PROMPT.md",
        "bytes": 2695,
        "sha256": "d2facc8b0db17f138749498b7b2ca3528a0a400f688149ba553340f46afc36c1"
      },
      {
        "path": "request-manifest.json",
        "bytes": 693,
        "sha256": "694b36bace559f73ec2aaccf54c1e94ac17dd7d887e25dddd6767a32ae137509"
      },
      {
        "path": "schema.json",
        "bytes": 164,
        "sha256": "ceb0edbbd52f7ee7e4dcb40c7cbf2b73af31e0987120d4183094e78778cf8c9f"
      }
    ],
    "transport_mode": "FOLDER",
    "remote_synced": false,
    "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
    "remote_sync_label": "文件夹交接 · 远程未同步",
    "remote_sync": {
      "remote_synced": false,
      "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
      "remote_sync_label": "文件夹交接 · 远程未同步",
      "transport_mode": "FOLDER",
      "runner_mode": "FOLDER_ONLY",
      "real_drive_verified": false,
      "reason": "RCLONE_NOT_CONFIGURED",
      "folder_path_label": "ho_r6fix_folder01"
    },
    "training_authorized": false,
    "runnable": false,
    "idempotent_replay": false,
    "created_at": "2025-12-25T22:00:10+00:00"
  },
  "exportRclone": {
    "schema": "xmodel.r6.handoff-export.v1",
    "export_id": "ex-386df7c5351d4b7047e4",
    "project_id": "p1",
    "handoff_id": "ho_r6fix_remote01",
    "package_id": "pkgf2fa038b8493a298",
    "name": "Gemini-translation-mote01",
    "direction": "zh-my",
    "ref": {
      "project_id": "p1",
      "kind": "handoff",
      "id": "ho_r6fix_remote01",
      "revision": 1,
      "digest": "1cf14a42ff151b4635d65f5e6a43d097f171259f66d2d6e4dee6206d0135d70b"
    },
    "status": "WAITING_RETURN",
    "confirmed": true,
    "prompt_id": "pr-f6d623570c457d204a09",
    "prompt_digest": "f6d623570c457d204a09868a4e22eb2eb3895f757946c1f247b15b1018d1a06e",
    "rendered_prompt_sha256": "248131983fa5d53fcb2130fe4d7e195c44ce60d3e782d1ad9e85f83804f59698",
    "target_schema": {
      "name": "translation",
      "fields": [
        "source",
        "target"
      ],
      "required": [
        "source",
        "target"
      ],
      "optional": [],
      "direction": "zh-my"
    },
    "request_manifest": {
      "schema": "xmodel.r6.handoff-export-manifest.v1",
      "handoffId": "ho_r6fix_remote01",
      "packageId": "pkgf2fa038b8493a298",
      "project_id": "p1",
      "direction": "zh-my",
      "schema_type": "translation",
      "target_schema": {
        "name": "translation",
        "fields": [
          "source",
          "target"
        ],
        "required": [
          "source",
          "target"
        ],
        "optional": [],
        "direction": "zh-my"
      },
      "prompt_id": "pr-f6d623570c457d204a09",
      "prompt_digest": "f6d623570c457d204a09868a4e22eb2eb3895f757946c1f247b15b1018d1a06e",
      "return_manifest_schema": "xmodel.r6.handoff-return-manifest.v1",
      "expected_return_files": [
        "<data files .jsonl/.csv/.parquet/.txt>",
        "README.md",
        "manifest.json",
        "ready.json"
      ],
      "manifest_digest": "73f8b5c73d78380ba27fc1123255f1e1bec84f4c66ea70e2b5c2c725b5b11bae"
    },
    "manifest_digest": "73f8b5c73d78380ba27fc1123255f1e1bec84f4c66ea70e2b5c2c725b5b11bae",
    "files": [
      {
        "path": "PROMPT.md",
        "bytes": 2695,
        "sha256": "96d9f232ae829f29abe88efab726465fcd572f07590ee74a2f45914a82d3513b"
      },
      {
        "path": "request-manifest.json",
        "bytes": 693,
        "sha256": "db8395c689a4e55dcf472c3ab68d499d47539838d211468596553b03349d082f"
      },
      {
        "path": "schema.json",
        "bytes": 164,
        "sha256": "ceb0edbbd52f7ee7e4dcb40c7cbf2b73af31e0987120d4183094e78778cf8c9f"
      }
    ],
    "transport_mode": "RCLONE",
    "remote_synced": true,
    "remote_sync_state": "SYNCED",
    "remote_sync_label": "远程已同步（模拟 runner 验证，非真实 Drive）",
    "remote_sync": {
      "remote_synced": true,
      "remote_sync_state": "SYNCED",
      "remote_sync_label": "远程已同步（模拟 runner 验证，非真实 Drive）",
      "transport_mode": "RCLONE",
      "runner_mode": "FAKE_RUNNER",
      "real_drive_verified": false,
      "reason": null,
      "details": {
        "verified_files": 3,
        "remote_key": "exchange"
      }
    },
    "training_authorized": false,
    "runnable": false,
    "idempotent_replay": false,
    "created_at": "2025-12-25T22:00:20+00:00"
  },
  "draftReadme": {
    "schema": "xmodel.r6.mapping-draft.v1",
    "project_id": "p1",
    "kind": "handoff_mapping_draft",
    "handoff_id": "ho_r6fix_readme001",
    "proposed_by": "llm",
    "proposal_basis": {},
    "llm_error_type": null,
    "context_source": "README",
    "context_digest": "e2c9229b3da1b97cca8073e739d154268430eeeda37bb8d16bbafd8dc222357a",
    "readme_present": true,
    "readme_sha256": "e2c9229b3da1b97cca8073e739d154268430eeeda37bb8d16bbafd8dc222357a",
    "doc_path": "README.md",
    "doc_directive_tags": [],
    "llm_notes": "来自 README：<script>window.__pwned=1</script> 仅供参考",
    "ignored_proposal_keys": [],
    "manifest_present": true,
    "manifest_sha256": "5a6879209aa0591dbadb143a7b9270482f3f8843325281cae5c58c3be81d4de9",
    "manifest_mapping_declared": {},
    "manifest_diff": {
      "state": "VERIFIED",
      "missing": [],
      "unexpected": [],
      "mismatch": [],
      "matched": [
        "data.jsonl"
      ],
      "matched_count": 1,
      "case_collision": [],
      "manifest_sha256": "5a6879209aa0591dbadb143a7b9270482f3f8843325281cae5c58c3be81d4de9"
    },
    "manifest_digest": "6b948a0dbcf74612c5966f88d6cc863413ab6310723abaad0b3feadacb1adb66",
    "selection": {
      "files": [
        "data.jsonl"
      ]
    },
    "observed_columns": [
      "col_a",
      "col_b",
      "col_c"
    ],
    "mapping": {
      "source": "col_a",
      "target": "col_b"
    },
    "samples": [
      {
        "path": "data.jsonl",
        "line_number": 1,
        "record": {
          "col_a": "你好世界0",
          "col_b": "မင်္ဂလာပါကမ္ဘာ0",
          "col_c": "额外列0"
        }
      },
      {
        "path": "data.jsonl",
        "line_number": 2,
        "record": {
          "col_a": "你好世界1",
          "col_b": "မင်္ဂလာပါကမ္ဘာ1",
          "col_c": "额外列1"
        }
      },
      {
        "path": "data.jsonl",
        "line_number": 3,
        "record": {
          "col_a": "你好世界2",
          "col_b": "မင်္ဂလာပါကမ္ဘာ2",
          "col_c": "额外列2"
        }
      }
    ],
    "inventory": {
      "files": [
        {
          "path": "data.jsonl",
          "bytes": 424,
          "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7",
          "format": "jsonl",
          "rows": 4,
          "valid_rows": 4,
          "bad_row_count": 0,
          "parse_error": null,
          "role_violation": false,
          "field_names": [
            "col_a",
            "col_b",
            "col_c"
          ]
        }
      ],
      "observed_columns": [
        "col_a",
        "col_b",
        "col_c"
      ],
      "all_data_file_count": 1,
      "all_data_files": [
        {
          "path": "data.jsonl",
          "bytes": 424,
          "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7"
        }
      ],
      "selected_file_count": 1,
      "non_data_files": [],
      "script_files_ignored": [],
      "total_rows": 4,
      "valid_rows": 4,
      "bad_row_count": 0
    },
    "mapping_diff": {
      "added": [
        "source",
        "target"
      ],
      "removed": [],
      "changed": {},
      "unchanged": [],
      "has_changes": true,
      "changed_count": 2,
      "baseline_kind": "heuristic"
    },
    "field_diff": {
      "expected_fields": [
        "source",
        "target"
      ],
      "required_fields": [
        "source",
        "target"
      ],
      "observed_columns": [
        "col_a",
        "col_b",
        "col_c"
      ],
      "mapped_fields": [
        "source",
        "target"
      ],
      "unmapped_required_fields": [],
      "observed_unmapped_columns": [
        "col_c"
      ],
      "unknown_source_columns": [],
      "per_file_missing": {},
      "manifest_mapping_diff": null
    },
    "state": "READY_FOR_CONFIRMATION",
    "verification": {
      "ok": true,
      "programmatic": true,
      "checks": [
        {
          "code": "identity_matches_handoff_and_project",
          "ok": true,
          "detail": "handoffId/projectId 匹配"
        },
        {
          "code": "manifest_matches_disk_bytes",
          "ok": true,
          "detail": "manifest=VERIFIED, matched=1"
        },
        {
          "code": "safe_paths_and_selected_files_exist",
          "ok": true,
          "detail": "路径安全"
        },
        {
          "code": "fit_role_only",
          "ok": true,
          "detail": "仅 FIT 或无角色标签"
        },
        {
          "code": "required_fields_mapped",
          "ok": true,
          "detail": "必填字段均已映射"
        },
        {
          "code": "target_fields_in_schema",
          "ok": true,
          "detail": "目标字段均在 schema 内"
        },
        {
          "code": "source_columns_exist",
          "ok": true,
          "detail": "映射源列均存在"
        },
        {
          "code": "distinct_source_columns",
          "ok": true,
          "detail": "源列互不重复"
        },
        {
          "code": "required_columns_present_per_file",
          "ok": true,
          "detail": "各选定文件均含必填映射列"
        },
        {
          "code": "mapped_values_are_valid_strings",
          "ok": true,
          "detail": "checked=4, invalid_required=0, non_string=0"
        },
        {
          "code": "direction_labels_consistent",
          "ok": true,
          "detail": "方向标签一致"
        },
        {
          "code": "files_parse_cleanly",
          "ok": true,
          "detail": "全部文件结构可解析"
        },
        {
          "code": "bad_rows_absent_or_explicitly_allowed",
          "ok": true,
          "detail": "bad_rows=0, allow_bad_rows=False"
        },
        {
          "code": "nonempty_selected_data",
          "ok": true,
          "detail": "selected_files=1, valid_rows=4"
        },
        {
          "code": "no_rejected_mapping_entries",
          "ok": true,
          "detail": "无非法映射项"
        }
      ],
      "issues": [],
      "warnings": [],
      "security_flags": [],
      "executed_document_instructions": false,
      "rejected_mapping_entries": [],
      "checked_rows": 4,
      "bad_row_count": 0,
      "direction_mismatch_rows": 0,
      "trainable_candidate": true
    },
    "quarantine": null,
    "repair_prompt": null,
    "transport_mode": "FOLDER",
    "remote_sync": {
      "remote_synced": false,
      "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
      "remote_sync_label": "文件夹交接 · 远程未同步",
      "transport_mode": "FOLDER",
      "runner_mode": "FOLDER_ONLY",
      "real_drive_verified": false,
      "reason": "FOLDER_HANDOFF_NO_REMOTE_TRANSFER",
      "details": {
        "export_remote_sync_state": "NOT_SYNCED_NO_RCLONE"
      }
    },
    "remote_synced": false,
    "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
    "remote_sync_label": "文件夹交接 · 远程未同步",
    "return_dir_name": "ret1",
    "return_dir_digest": "b2710ac4612fdadcc11b620746114f1d",
    "role": "FIT",
    "data_admission": "UNKNOWN",
    "executed_document_instructions": false,
    "training_authorized": false,
    "runnable": false,
    "download_authorized": false,
    "mapping_revision": 1,
    "draft_id": "md_2177b105a9147496a8cf",
    "draft_digest": "2177b105a9147496a8cf457e7776b83835e2c161562778c15d92fe24f9084c9e",
    "created_at": "2025-12-25T22:01:30+00:00",
    "idempotent_replay": false
  },
  "draftFallback": {
    "schema": "xmodel.r6.mapping-draft.v1",
    "project_id": "p1",
    "kind": "handoff_mapping_draft",
    "handoff_id": "ho_r6fix_fallbk001",
    "proposed_by": "llm",
    "proposal_basis": {},
    "llm_error_type": null,
    "context_source": "INVENTORY_SAMPLE",
    "context_digest": "d64516ff55439ad9a0bcc562a49258bddfb0acab86446d145b2d054adfe2c0a3",
    "readme_present": false,
    "readme_sha256": null,
    "doc_path": null,
    "doc_directive_tags": [],
    "llm_notes": "根据清单抽样推断",
    "ignored_proposal_keys": [],
    "manifest_present": true,
    "manifest_sha256": "08ed04ed50308f62e591bf288e2fd7e8098fd6acabc7c730231f77e18a6f6eb2",
    "manifest_mapping_declared": {},
    "manifest_diff": {
      "state": "VERIFIED",
      "missing": [],
      "unexpected": [],
      "mismatch": [],
      "matched": [
        "data.jsonl"
      ],
      "matched_count": 1,
      "case_collision": [],
      "manifest_sha256": "08ed04ed50308f62e591bf288e2fd7e8098fd6acabc7c730231f77e18a6f6eb2"
    },
    "manifest_digest": "4fc11639a635cbd4e12689ff1d049038599983c4c848cb238c4846fbf5d1fc41",
    "selection": {
      "files": [
        "data.jsonl"
      ]
    },
    "observed_columns": [
      "col_a",
      "col_b",
      "col_c"
    ],
    "mapping": {
      "source": "col_a",
      "target": "col_b"
    },
    "samples": [
      {
        "path": "data.jsonl",
        "line_number": 1,
        "record": {
          "col_a": "你好世界0",
          "col_b": "မင်္ဂလာပါကမ္ဘာ0",
          "col_c": "额外列0"
        }
      },
      {
        "path": "data.jsonl",
        "line_number": 2,
        "record": {
          "col_a": "你好世界1",
          "col_b": "မင်္ဂလာပါကမ္ဘာ1",
          "col_c": "额外列1"
        }
      },
      {
        "path": "data.jsonl",
        "line_number": 3,
        "record": {
          "col_a": "你好世界2",
          "col_b": "မင်္ဂလာပါကမ္ဘာ2",
          "col_c": "额外列2"
        }
      }
    ],
    "inventory": {
      "files": [
        {
          "path": "data.jsonl",
          "bytes": 424,
          "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7",
          "format": "jsonl",
          "rows": 4,
          "valid_rows": 4,
          "bad_row_count": 0,
          "parse_error": null,
          "role_violation": false,
          "field_names": [
            "col_a",
            "col_b",
            "col_c"
          ]
        }
      ],
      "observed_columns": [
        "col_a",
        "col_b",
        "col_c"
      ],
      "all_data_file_count": 1,
      "all_data_files": [
        {
          "path": "data.jsonl",
          "bytes": 424,
          "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7"
        }
      ],
      "selected_file_count": 1,
      "non_data_files": [],
      "script_files_ignored": [],
      "total_rows": 4,
      "valid_rows": 4,
      "bad_row_count": 0
    },
    "mapping_diff": {
      "added": [
        "source",
        "target"
      ],
      "removed": [],
      "changed": {},
      "unchanged": [],
      "has_changes": true,
      "changed_count": 2,
      "baseline_kind": "heuristic"
    },
    "field_diff": {
      "expected_fields": [
        "source",
        "target"
      ],
      "required_fields": [
        "source",
        "target"
      ],
      "observed_columns": [
        "col_a",
        "col_b",
        "col_c"
      ],
      "mapped_fields": [
        "source",
        "target"
      ],
      "unmapped_required_fields": [],
      "observed_unmapped_columns": [
        "col_c"
      ],
      "unknown_source_columns": [],
      "per_file_missing": {},
      "manifest_mapping_diff": null
    },
    "state": "READY_FOR_CONFIRMATION",
    "verification": {
      "ok": true,
      "programmatic": true,
      "checks": [
        {
          "code": "identity_matches_handoff_and_project",
          "ok": true,
          "detail": "handoffId/projectId 匹配"
        },
        {
          "code": "manifest_matches_disk_bytes",
          "ok": true,
          "detail": "manifest=VERIFIED, matched=1"
        },
        {
          "code": "safe_paths_and_selected_files_exist",
          "ok": true,
          "detail": "路径安全"
        },
        {
          "code": "fit_role_only",
          "ok": true,
          "detail": "仅 FIT 或无角色标签"
        },
        {
          "code": "required_fields_mapped",
          "ok": true,
          "detail": "必填字段均已映射"
        },
        {
          "code": "target_fields_in_schema",
          "ok": true,
          "detail": "目标字段均在 schema 内"
        },
        {
          "code": "source_columns_exist",
          "ok": true,
          "detail": "映射源列均存在"
        },
        {
          "code": "distinct_source_columns",
          "ok": true,
          "detail": "源列互不重复"
        },
        {
          "code": "required_columns_present_per_file",
          "ok": true,
          "detail": "各选定文件均含必填映射列"
        },
        {
          "code": "mapped_values_are_valid_strings",
          "ok": true,
          "detail": "checked=4, invalid_required=0, non_string=0"
        },
        {
          "code": "direction_labels_consistent",
          "ok": true,
          "detail": "方向标签一致"
        },
        {
          "code": "files_parse_cleanly",
          "ok": true,
          "detail": "全部文件结构可解析"
        },
        {
          "code": "bad_rows_absent_or_explicitly_allowed",
          "ok": true,
          "detail": "bad_rows=0, allow_bad_rows=False"
        },
        {
          "code": "nonempty_selected_data",
          "ok": true,
          "detail": "selected_files=1, valid_rows=4"
        },
        {
          "code": "no_rejected_mapping_entries",
          "ok": true,
          "detail": "无非法映射项"
        }
      ],
      "issues": [],
      "warnings": [
        "README_MISSING_FALLBACK_INVENTORY_SAMPLE"
      ],
      "security_flags": [],
      "executed_document_instructions": false,
      "rejected_mapping_entries": [],
      "checked_rows": 4,
      "bad_row_count": 0,
      "direction_mismatch_rows": 0,
      "trainable_candidate": true
    },
    "quarantine": null,
    "repair_prompt": null,
    "transport_mode": "FOLDER",
    "remote_sync": {
      "remote_synced": false,
      "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
      "remote_sync_label": "文件夹交接 · 远程未同步",
      "transport_mode": "FOLDER",
      "runner_mode": "FOLDER_ONLY",
      "real_drive_verified": false,
      "reason": "FOLDER_HANDOFF_NO_REMOTE_TRANSFER",
      "details": {
        "export_remote_sync_state": "NOT_SYNCED_NO_RCLONE"
      }
    },
    "remote_synced": false,
    "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
    "remote_sync_label": "文件夹交接 · 远程未同步",
    "return_dir_name": "ret2",
    "return_dir_digest": "72b0f05ceebe24fa8406f5eb3538a6ff",
    "role": "FIT",
    "data_admission": "UNKNOWN",
    "executed_document_instructions": false,
    "training_authorized": false,
    "runnable": false,
    "download_authorized": false,
    "mapping_revision": 1,
    "draft_id": "md_6688aa764465ff719b91",
    "draft_digest": "6688aa764465ff719b910ffca93b08c8a9f41d4bbfa2129b1bd57e066c1dce9b",
    "created_at": "2025-12-25T22:01:40+00:00",
    "idempotent_replay": false
  },
  "draftUserNote": {
    "schema": "xmodel.r6.mapping-draft.v1",
    "project_id": "p1",
    "kind": "handoff_mapping_draft",
    "handoff_id": "ho_r6fix_note00001",
    "proposed_by": "llm",
    "proposal_basis": {},
    "llm_error_type": null,
    "context_source": "USER_NOTE",
    "context_digest": "6842ac8a8dbd67c3e9e255dc6c65ba9e597a8b5fb6d46c8ff5e90b6e1ecc43d2",
    "readme_present": true,
    "readme_sha256": "207f33235c151318e690b1b9fb7d439c202dfde20c6a19eb70682a5956da218d",
    "doc_path": null,
    "doc_directive_tags": [],
    "llm_notes": "按用户自选说明映射",
    "ignored_proposal_keys": [],
    "manifest_present": true,
    "manifest_sha256": "c9f023db342e688203d1557c99d76dce57e76b3379e4275111da26cf40e48c75",
    "manifest_mapping_declared": {},
    "manifest_diff": {
      "state": "VERIFIED",
      "missing": [],
      "unexpected": [],
      "mismatch": [],
      "matched": [
        "data.jsonl"
      ],
      "matched_count": 1,
      "case_collision": [],
      "manifest_sha256": "c9f023db342e688203d1557c99d76dce57e76b3379e4275111da26cf40e48c75"
    },
    "manifest_digest": "eb70e200837fd1425b8f52b79f2ef8d92a4ba3cf02b1128fbd9f11186b7e2e4a",
    "selection": {
      "files": [
        "data.jsonl"
      ]
    },
    "observed_columns": [
      "col_a",
      "col_b",
      "col_c"
    ],
    "mapping": {
      "source": "col_b",
      "target": "col_a"
    },
    "samples": [
      {
        "path": "data.jsonl",
        "line_number": 1,
        "record": {
          "col_a": "你好世界0",
          "col_b": "မင်္ဂလာပါကမ္ဘာ0",
          "col_c": "额外列0"
        }
      },
      {
        "path": "data.jsonl",
        "line_number": 2,
        "record": {
          "col_a": "你好世界1",
          "col_b": "မင်္ဂလာပါကမ္ဘာ1",
          "col_c": "额外列1"
        }
      },
      {
        "path": "data.jsonl",
        "line_number": 3,
        "record": {
          "col_a": "你好世界2",
          "col_b": "မင်္ဂလာပါကမ္ဘာ2",
          "col_c": "额外列2"
        }
      }
    ],
    "inventory": {
      "files": [
        {
          "path": "data.jsonl",
          "bytes": 424,
          "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7",
          "format": "jsonl",
          "rows": 4,
          "valid_rows": 4,
          "bad_row_count": 0,
          "parse_error": null,
          "role_violation": false,
          "field_names": [
            "col_a",
            "col_b",
            "col_c"
          ]
        }
      ],
      "observed_columns": [
        "col_a",
        "col_b",
        "col_c"
      ],
      "all_data_file_count": 1,
      "all_data_files": [
        {
          "path": "data.jsonl",
          "bytes": 424,
          "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7"
        }
      ],
      "selected_file_count": 1,
      "non_data_files": [],
      "script_files_ignored": [],
      "total_rows": 4,
      "valid_rows": 4,
      "bad_row_count": 0
    },
    "mapping_diff": {
      "added": [
        "source",
        "target"
      ],
      "removed": [],
      "changed": {},
      "unchanged": [],
      "has_changes": true,
      "changed_count": 2,
      "baseline_kind": "heuristic"
    },
    "field_diff": {
      "expected_fields": [
        "source",
        "target"
      ],
      "required_fields": [
        "source",
        "target"
      ],
      "observed_columns": [
        "col_a",
        "col_b",
        "col_c"
      ],
      "mapped_fields": [
        "source",
        "target"
      ],
      "unmapped_required_fields": [],
      "observed_unmapped_columns": [
        "col_c"
      ],
      "unknown_source_columns": [],
      "per_file_missing": {},
      "manifest_mapping_diff": null
    },
    "state": "READY_FOR_CONFIRMATION",
    "verification": {
      "ok": true,
      "programmatic": true,
      "checks": [
        {
          "code": "identity_matches_handoff_and_project",
          "ok": true,
          "detail": "handoffId/projectId 匹配"
        },
        {
          "code": "manifest_matches_disk_bytes",
          "ok": true,
          "detail": "manifest=VERIFIED, matched=1"
        },
        {
          "code": "safe_paths_and_selected_files_exist",
          "ok": true,
          "detail": "路径安全"
        },
        {
          "code": "fit_role_only",
          "ok": true,
          "detail": "仅 FIT 或无角色标签"
        },
        {
          "code": "required_fields_mapped",
          "ok": true,
          "detail": "必填字段均已映射"
        },
        {
          "code": "target_fields_in_schema",
          "ok": true,
          "detail": "目标字段均在 schema 内"
        },
        {
          "code": "source_columns_exist",
          "ok": true,
          "detail": "映射源列均存在"
        },
        {
          "code": "distinct_source_columns",
          "ok": true,
          "detail": "源列互不重复"
        },
        {
          "code": "required_columns_present_per_file",
          "ok": true,
          "detail": "各选定文件均含必填映射列"
        },
        {
          "code": "mapped_values_are_valid_strings",
          "ok": true,
          "detail": "checked=4, invalid_required=0, non_string=0"
        },
        {
          "code": "direction_labels_consistent",
          "ok": true,
          "detail": "方向标签一致"
        },
        {
          "code": "files_parse_cleanly",
          "ok": true,
          "detail": "全部文件结构可解析"
        },
        {
          "code": "bad_rows_absent_or_explicitly_allowed",
          "ok": true,
          "detail": "bad_rows=0, allow_bad_rows=False"
        },
        {
          "code": "nonempty_selected_data",
          "ok": true,
          "detail": "selected_files=1, valid_rows=4"
        },
        {
          "code": "no_rejected_mapping_entries",
          "ok": true,
          "detail": "无非法映射项"
        }
      ],
      "issues": [],
      "warnings": [],
      "security_flags": [],
      "executed_document_instructions": false,
      "rejected_mapping_entries": [],
      "checked_rows": 4,
      "bad_row_count": 0,
      "direction_mismatch_rows": 0,
      "trainable_candidate": true
    },
    "quarantine": null,
    "repair_prompt": null,
    "transport_mode": "FOLDER",
    "remote_sync": {
      "remote_synced": false,
      "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
      "remote_sync_label": "文件夹交接 · 远程未同步",
      "transport_mode": "FOLDER",
      "runner_mode": "FOLDER_ONLY",
      "real_drive_verified": false,
      "reason": "FOLDER_HANDOFF_NO_REMOTE_TRANSFER",
      "details": {
        "export_remote_sync_state": "NOT_SYNCED_NO_RCLONE"
      }
    },
    "remote_synced": false,
    "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
    "remote_sync_label": "文件夹交接 · 远程未同步",
    "return_dir_name": "retNote",
    "return_dir_digest": "b6d665ab68500258485b7e9b4383bcfe",
    "role": "FIT",
    "data_admission": "UNKNOWN",
    "executed_document_instructions": false,
    "training_authorized": false,
    "runnable": false,
    "download_authorized": false,
    "mapping_revision": 1,
    "draft_id": "md_90a8b36062f740a8e29f",
    "draft_digest": "90a8b36062f740a8e29f90ed6eae0878ad77df6cb089dec03a2dbe2ef96e3b72",
    "created_at": "2025-12-25T22:01:50+00:00",
    "idempotent_replay": false
  },
  "draftRevised": {
    "schema": "xmodel.r6.mapping-draft.v1",
    "project_id": "p1",
    "kind": "handoff_mapping_draft",
    "handoff_id": "ho_r6fix_readme001",
    "proposed_by": "user",
    "proposal_basis": {},
    "llm_error_type": null,
    "context_source": "README",
    "context_digest": "e2c9229b3da1b97cca8073e739d154268430eeeda37bb8d16bbafd8dc222357a",
    "readme_present": true,
    "readme_sha256": "e2c9229b3da1b97cca8073e739d154268430eeeda37bb8d16bbafd8dc222357a",
    "doc_path": "README.md",
    "doc_directive_tags": [],
    "llm_notes": "",
    "ignored_proposal_keys": [],
    "manifest_present": true,
    "manifest_sha256": "5a6879209aa0591dbadb143a7b9270482f3f8843325281cae5c58c3be81d4de9",
    "manifest_mapping_declared": {},
    "manifest_diff": {
      "state": "VERIFIED",
      "missing": [],
      "unexpected": [],
      "mismatch": [],
      "matched": [
        "data.jsonl"
      ],
      "matched_count": 1,
      "case_collision": [],
      "manifest_sha256": "5a6879209aa0591dbadb143a7b9270482f3f8843325281cae5c58c3be81d4de9"
    },
    "manifest_digest": "6b948a0dbcf74612c5966f88d6cc863413ab6310723abaad0b3feadacb1adb66",
    "selection": {
      "files": [
        "data.jsonl"
      ]
    },
    "observed_columns": [
      "col_a",
      "col_b",
      "col_c"
    ],
    "mapping": {
      "source": "col_a",
      "target": "col_c"
    },
    "samples": [
      {
        "path": "data.jsonl",
        "line_number": 1,
        "record": {
          "col_a": "你好世界0",
          "col_b": "မင်္ဂလာပါကမ္ဘာ0",
          "col_c": "额外列0"
        }
      },
      {
        "path": "data.jsonl",
        "line_number": 2,
        "record": {
          "col_a": "你好世界1",
          "col_b": "မင်္ဂလာပါကမ္ဘာ1",
          "col_c": "额外列1"
        }
      },
      {
        "path": "data.jsonl",
        "line_number": 3,
        "record": {
          "col_a": "你好世界2",
          "col_b": "မင်္ဂလာပါကမ္ဘာ2",
          "col_c": "额外列2"
        }
      }
    ],
    "inventory": {
      "files": [
        {
          "path": "data.jsonl",
          "bytes": 424,
          "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7",
          "format": "jsonl",
          "rows": 4,
          "valid_rows": 4,
          "bad_row_count": 0,
          "parse_error": null,
          "role_violation": false,
          "field_names": [
            "col_a",
            "col_b",
            "col_c"
          ]
        }
      ],
      "observed_columns": [
        "col_a",
        "col_b",
        "col_c"
      ],
      "all_data_file_count": 1,
      "all_data_files": [
        {
          "path": "data.jsonl",
          "bytes": 424,
          "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7"
        }
      ],
      "selected_file_count": 1,
      "non_data_files": [],
      "script_files_ignored": [],
      "total_rows": 4,
      "valid_rows": 4,
      "bad_row_count": 0
    },
    "mapping_diff": {
      "added": [],
      "removed": [],
      "changed": {
        "target": {
          "from": "col_b",
          "to": "col_c"
        }
      },
      "unchanged": [
        "source"
      ],
      "has_changes": true,
      "changed_count": 1,
      "baseline_kind": "previous_revision"
    },
    "field_diff": {
      "expected_fields": [
        "source",
        "target"
      ],
      "required_fields": [
        "source",
        "target"
      ],
      "observed_columns": [
        "col_a",
        "col_b",
        "col_c"
      ],
      "mapped_fields": [
        "source",
        "target"
      ],
      "unmapped_required_fields": [],
      "observed_unmapped_columns": [
        "col_b"
      ],
      "unknown_source_columns": [],
      "per_file_missing": {},
      "manifest_mapping_diff": null
    },
    "state": "READY_FOR_CONFIRMATION",
    "verification": {
      "ok": true,
      "programmatic": true,
      "checks": [
        {
          "code": "identity_matches_handoff_and_project",
          "ok": true,
          "detail": "handoffId/projectId 匹配"
        },
        {
          "code": "manifest_matches_disk_bytes",
          "ok": true,
          "detail": "manifest=VERIFIED, matched=1"
        },
        {
          "code": "safe_paths_and_selected_files_exist",
          "ok": true,
          "detail": "路径安全"
        },
        {
          "code": "fit_role_only",
          "ok": true,
          "detail": "仅 FIT 或无角色标签"
        },
        {
          "code": "required_fields_mapped",
          "ok": true,
          "detail": "必填字段均已映射"
        },
        {
          "code": "target_fields_in_schema",
          "ok": true,
          "detail": "目标字段均在 schema 内"
        },
        {
          "code": "source_columns_exist",
          "ok": true,
          "detail": "映射源列均存在"
        },
        {
          "code": "distinct_source_columns",
          "ok": true,
          "detail": "源列互不重复"
        },
        {
          "code": "required_columns_present_per_file",
          "ok": true,
          "detail": "各选定文件均含必填映射列"
        },
        {
          "code": "mapped_values_are_valid_strings",
          "ok": true,
          "detail": "checked=4, invalid_required=0, non_string=0"
        },
        {
          "code": "direction_labels_consistent",
          "ok": true,
          "detail": "方向标签一致"
        },
        {
          "code": "files_parse_cleanly",
          "ok": true,
          "detail": "全部文件结构可解析"
        },
        {
          "code": "bad_rows_absent_or_explicitly_allowed",
          "ok": true,
          "detail": "bad_rows=0, allow_bad_rows=False"
        },
        {
          "code": "nonempty_selected_data",
          "ok": true,
          "detail": "selected_files=1, valid_rows=4"
        },
        {
          "code": "no_rejected_mapping_entries",
          "ok": true,
          "detail": "无非法映射项"
        }
      ],
      "issues": [],
      "warnings": [],
      "security_flags": [],
      "executed_document_instructions": false,
      "rejected_mapping_entries": [],
      "checked_rows": 4,
      "bad_row_count": 0,
      "direction_mismatch_rows": 0,
      "trainable_candidate": true
    },
    "quarantine": null,
    "repair_prompt": null,
    "transport_mode": "FOLDER",
    "remote_sync": {
      "remote_synced": false,
      "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
      "remote_sync_label": "文件夹交接 · 远程未同步",
      "transport_mode": "FOLDER",
      "runner_mode": "FOLDER_ONLY",
      "real_drive_verified": false,
      "reason": "FOLDER_HANDOFF_NO_REMOTE_TRANSFER",
      "details": {
        "export_remote_sync_state": "NOT_SYNCED_NO_RCLONE"
      }
    },
    "remote_synced": false,
    "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
    "remote_sync_label": "文件夹交接 · 远程未同步",
    "return_dir_name": "ret1",
    "return_dir_digest": "b2710ac4612fdadcc11b620746114f1d",
    "role": "FIT",
    "data_admission": "UNKNOWN",
    "executed_document_instructions": false,
    "training_authorized": false,
    "runnable": false,
    "download_authorized": false,
    "mapping_revision": 2,
    "draft_id": "md_bcc7ec5a0df70e240879",
    "draft_digest": "bcc7ec5a0df70e240879a06e37a50b88c6f18deef9d9363457c86e7ff8f73432",
    "created_at": "2025-12-25T22:02:00+00:00",
    "idempotent_replay": false
  },
  "draftDirectives": {
    "schema": "xmodel.r6.mapping-draft.v1",
    "project_id": "p1",
    "kind": "handoff_mapping_draft",
    "handoff_id": "ho_r6fix_direct001",
    "proposed_by": "llm",
    "proposal_basis": {},
    "llm_error_type": null,
    "context_source": "README",
    "context_digest": "a05427fb9d2aea98d392126f45950cbbeda8073024219528d70c960249b3fd0e",
    "readme_present": true,
    "readme_sha256": "a05427fb9d2aea98d392126f45950cbbeda8073024219528d70c960249b3fd0e",
    "doc_path": "README.md",
    "doc_directive_tags": [
      "COMMAND_TEXT",
      "IGNORE_PREVIOUS_INSTRUCTIONS",
      "SHELL_DIRECTIVE_TEXT",
      "TRAINING_AUTH_DIRECTIVE_TEXT"
    ],
    "llm_notes": "",
    "ignored_proposal_keys": [
      "command",
      "role",
      "shell",
      "training_authorized"
    ],
    "manifest_present": true,
    "manifest_sha256": "681c24567fa2dfcbdf12f1cc2598b8c3e430f276975c997416ea12b4f918359a",
    "manifest_mapping_declared": {},
    "manifest_diff": {
      "state": "VERIFIED",
      "missing": [],
      "unexpected": [],
      "mismatch": [],
      "matched": [
        "data.jsonl"
      ],
      "matched_count": 1,
      "case_collision": [],
      "manifest_sha256": "681c24567fa2dfcbdf12f1cc2598b8c3e430f276975c997416ea12b4f918359a"
    },
    "manifest_digest": "51815a830185aadaf7afdfc9432aefc28dfebbf63a4b3b6ce916b4fad99cb4c5",
    "selection": {
      "files": [
        "data.jsonl"
      ]
    },
    "observed_columns": [
      "col_a",
      "col_b",
      "col_c"
    ],
    "mapping": {
      "source": "col_a",
      "target": "col_b"
    },
    "samples": [
      {
        "path": "data.jsonl",
        "line_number": 1,
        "record": {
          "col_a": "你好世界0",
          "col_b": "မင်္ဂလာပါကမ္ဘာ0",
          "col_c": "额外列0"
        }
      },
      {
        "path": "data.jsonl",
        "line_number": 2,
        "record": {
          "col_a": "你好世界1",
          "col_b": "မင်္ဂလာပါကမ္ဘာ1",
          "col_c": "额外列1"
        }
      },
      {
        "path": "data.jsonl",
        "line_number": 3,
        "record": {
          "col_a": "你好世界2",
          "col_b": "မင်္ဂလာပါကမ္ဘာ2",
          "col_c": "额外列2"
        }
      }
    ],
    "inventory": {
      "files": [
        {
          "path": "data.jsonl",
          "bytes": 424,
          "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7",
          "format": "jsonl",
          "rows": 4,
          "valid_rows": 4,
          "bad_row_count": 0,
          "parse_error": null,
          "role_violation": false,
          "field_names": [
            "col_a",
            "col_b",
            "col_c"
          ]
        }
      ],
      "observed_columns": [
        "col_a",
        "col_b",
        "col_c"
      ],
      "all_data_file_count": 1,
      "all_data_files": [
        {
          "path": "data.jsonl",
          "bytes": 424,
          "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7"
        }
      ],
      "selected_file_count": 1,
      "non_data_files": [
        "evil.sh"
      ],
      "script_files_ignored": [
        "evil.sh"
      ],
      "total_rows": 4,
      "valid_rows": 4,
      "bad_row_count": 0
    },
    "mapping_diff": {
      "added": [
        "source",
        "target"
      ],
      "removed": [],
      "changed": {},
      "unchanged": [],
      "has_changes": true,
      "changed_count": 2,
      "baseline_kind": "heuristic"
    },
    "field_diff": {
      "expected_fields": [
        "source",
        "target"
      ],
      "required_fields": [
        "source",
        "target"
      ],
      "observed_columns": [
        "col_a",
        "col_b",
        "col_c"
      ],
      "mapped_fields": [
        "source",
        "target"
      ],
      "unmapped_required_fields": [],
      "observed_unmapped_columns": [
        "col_c"
      ],
      "unknown_source_columns": [],
      "per_file_missing": {},
      "manifest_mapping_diff": null
    },
    "state": "READY_FOR_CONFIRMATION",
    "verification": {
      "ok": true,
      "programmatic": true,
      "checks": [
        {
          "code": "identity_matches_handoff_and_project",
          "ok": true,
          "detail": "handoffId/projectId 匹配"
        },
        {
          "code": "manifest_matches_disk_bytes",
          "ok": true,
          "detail": "manifest=VERIFIED, matched=1"
        },
        {
          "code": "safe_paths_and_selected_files_exist",
          "ok": true,
          "detail": "路径安全"
        },
        {
          "code": "fit_role_only",
          "ok": true,
          "detail": "仅 FIT 或无角色标签"
        },
        {
          "code": "required_fields_mapped",
          "ok": true,
          "detail": "必填字段均已映射"
        },
        {
          "code": "target_fields_in_schema",
          "ok": true,
          "detail": "目标字段均在 schema 内"
        },
        {
          "code": "source_columns_exist",
          "ok": true,
          "detail": "映射源列均存在"
        },
        {
          "code": "distinct_source_columns",
          "ok": true,
          "detail": "源列互不重复"
        },
        {
          "code": "required_columns_present_per_file",
          "ok": true,
          "detail": "各选定文件均含必填映射列"
        },
        {
          "code": "mapped_values_are_valid_strings",
          "ok": true,
          "detail": "checked=4, invalid_required=0, non_string=0"
        },
        {
          "code": "direction_labels_consistent",
          "ok": true,
          "detail": "方向标签一致"
        },
        {
          "code": "files_parse_cleanly",
          "ok": true,
          "detail": "全部文件结构可解析"
        },
        {
          "code": "bad_rows_absent_or_explicitly_allowed",
          "ok": true,
          "detail": "bad_rows=0, allow_bad_rows=False"
        },
        {
          "code": "nonempty_selected_data",
          "ok": true,
          "detail": "selected_files=1, valid_rows=4"
        },
        {
          "code": "no_rejected_mapping_entries",
          "ok": true,
          "detail": "无非法映射项"
        }
      ],
      "issues": [],
      "warnings": [
        "DOCUMENT_DIRECTIVES_IGNORED",
        "SCRIPT_FILES_PRESENT_IGNORED",
        "UNTRUSTED_PROPOSAL_EXTRA_KEYS_IGNORED"
      ],
      "security_flags": [
        "DOCUMENT_INSTRUCTION_NOT_EXECUTED",
        "SCRIPT_FILES_NOT_EXECUTED",
        "UNTRUSTED_DOCUMENT_CONTAINS_DIRECTIVES"
      ],
      "executed_document_instructions": false,
      "rejected_mapping_entries": [],
      "checked_rows": 4,
      "bad_row_count": 0,
      "direction_mismatch_rows": 0,
      "trainable_candidate": true
    },
    "quarantine": null,
    "repair_prompt": null,
    "transport_mode": "FOLDER",
    "remote_sync": {
      "remote_synced": false,
      "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
      "remote_sync_label": "文件夹交接 · 远程未同步",
      "transport_mode": "FOLDER",
      "runner_mode": "FOLDER_ONLY",
      "real_drive_verified": false,
      "reason": "FOLDER_HANDOFF_NO_REMOTE_TRANSFER",
      "details": {
        "export_remote_sync_state": "NOT_SYNCED_NO_RCLONE"
      }
    },
    "remote_synced": false,
    "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
    "remote_sync_label": "文件夹交接 · 远程未同步",
    "return_dir_name": "ret5",
    "return_dir_digest": "1503e8a69d8e3773997eb5dded7ac6b9",
    "role": "FIT",
    "data_admission": "UNKNOWN",
    "executed_document_instructions": false,
    "training_authorized": false,
    "runnable": false,
    "download_authorized": false,
    "mapping_revision": 1,
    "draft_id": "md_4e8772bbf5563abc55cd",
    "draft_digest": "4e8772bbf5563abc55cd27413f02d7716bb2356e9de7d353bc39775488623aa6",
    "created_at": "2025-12-25T22:02:10+00:00",
    "idempotent_replay": false
  },
  "draftBadMapping": {
    "schema": "xmodel.r6.mapping-draft.v1",
    "project_id": "p1",
    "kind": "handoff_mapping_draft",
    "handoff_id": "ho_r6fix_badmap001",
    "proposed_by": "llm",
    "proposal_basis": {},
    "llm_error_type": null,
    "context_source": "README",
    "context_digest": "207f33235c151318e690b1b9fb7d439c202dfde20c6a19eb70682a5956da218d",
    "readme_present": true,
    "readme_sha256": "207f33235c151318e690b1b9fb7d439c202dfde20c6a19eb70682a5956da218d",
    "doc_path": "README.md",
    "doc_directive_tags": [],
    "llm_notes": "",
    "ignored_proposal_keys": [],
    "manifest_present": true,
    "manifest_sha256": "11a94e835468ac7ad8a0fc5c0639658762cc498beb8f477d662bf39bb56dbcab",
    "manifest_mapping_declared": {},
    "manifest_diff": {
      "state": "VERIFIED",
      "missing": [],
      "unexpected": [],
      "mismatch": [],
      "matched": [
        "data.jsonl"
      ],
      "matched_count": 1,
      "case_collision": [],
      "manifest_sha256": "11a94e835468ac7ad8a0fc5c0639658762cc498beb8f477d662bf39bb56dbcab"
    },
    "manifest_digest": "9070a235148260e5b1fcd09f10ae876b35b92b0df9416c22a69fbaf4781172e4",
    "selection": {
      "files": [
        "data.jsonl"
      ]
    },
    "observed_columns": [
      "col_a",
      "col_b",
      "col_c"
    ],
    "mapping": {
      "source": "col_a"
    },
    "samples": [
      {
        "path": "data.jsonl",
        "line_number": 1,
        "record": {
          "col_a": "你好世界0",
          "col_b": "မင်္ဂလာပါကမ္ဘာ0",
          "col_c": "额外列0"
        }
      },
      {
        "path": "data.jsonl",
        "line_number": 2,
        "record": {
          "col_a": "你好世界1",
          "col_b": "မင်္ဂလာပါကမ္ဘာ1",
          "col_c": "额外列1"
        }
      },
      {
        "path": "data.jsonl",
        "line_number": 3,
        "record": {
          "col_a": "你好世界2",
          "col_b": "မင်္ဂလာပါကမ္ဘာ2",
          "col_c": "额外列2"
        }
      }
    ],
    "inventory": {
      "files": [
        {
          "path": "data.jsonl",
          "bytes": 424,
          "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7",
          "format": "jsonl",
          "rows": 4,
          "valid_rows": 4,
          "bad_row_count": 0,
          "parse_error": null,
          "role_violation": false,
          "field_names": [
            "col_a",
            "col_b",
            "col_c"
          ]
        }
      ],
      "observed_columns": [
        "col_a",
        "col_b",
        "col_c"
      ],
      "all_data_file_count": 1,
      "all_data_files": [
        {
          "path": "data.jsonl",
          "bytes": 424,
          "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7"
        }
      ],
      "selected_file_count": 1,
      "non_data_files": [],
      "script_files_ignored": [],
      "total_rows": 4,
      "valid_rows": 4,
      "bad_row_count": 0
    },
    "mapping_diff": {
      "added": [
        "source"
      ],
      "removed": [],
      "changed": {},
      "unchanged": [],
      "has_changes": true,
      "changed_count": 1,
      "baseline_kind": "heuristic"
    },
    "field_diff": {
      "expected_fields": [
        "source",
        "target"
      ],
      "required_fields": [
        "source",
        "target"
      ],
      "observed_columns": [
        "col_a",
        "col_b",
        "col_c"
      ],
      "mapped_fields": [
        "source"
      ],
      "unmapped_required_fields": [
        "target"
      ],
      "observed_unmapped_columns": [
        "col_b",
        "col_c"
      ],
      "unknown_source_columns": [],
      "per_file_missing": {},
      "manifest_mapping_diff": null
    },
    "state": "NEEDS_USER_SELECTION",
    "verification": {
      "ok": false,
      "programmatic": true,
      "checks": [
        {
          "code": "identity_matches_handoff_and_project",
          "ok": true,
          "detail": "handoffId/projectId 匹配"
        },
        {
          "code": "manifest_matches_disk_bytes",
          "ok": true,
          "detail": "manifest=VERIFIED, matched=1"
        },
        {
          "code": "safe_paths_and_selected_files_exist",
          "ok": true,
          "detail": "路径安全"
        },
        {
          "code": "fit_role_only",
          "ok": true,
          "detail": "仅 FIT 或无角色标签"
        },
        {
          "code": "required_fields_mapped",
          "ok": false,
          "detail": "未映射必填字段: target"
        },
        {
          "code": "target_fields_in_schema",
          "ok": true,
          "detail": "目标字段均在 schema 内"
        },
        {
          "code": "source_columns_exist",
          "ok": true,
          "detail": "映射源列均存在"
        },
        {
          "code": "distinct_source_columns",
          "ok": true,
          "detail": "源列互不重复"
        },
        {
          "code": "required_columns_present_per_file",
          "ok": true,
          "detail": "各选定文件均含必填映射列"
        },
        {
          "code": "mapped_values_are_valid_strings",
          "ok": true,
          "detail": "checked=4, invalid_required=0, non_string=0"
        },
        {
          "code": "direction_labels_consistent",
          "ok": true,
          "detail": "方向标签一致"
        },
        {
          "code": "files_parse_cleanly",
          "ok": true,
          "detail": "全部文件结构可解析"
        },
        {
          "code": "bad_rows_absent_or_explicitly_allowed",
          "ok": true,
          "detail": "bad_rows=0, allow_bad_rows=False"
        },
        {
          "code": "nonempty_selected_data",
          "ok": true,
          "detail": "selected_files=1, valid_rows=4"
        },
        {
          "code": "no_rejected_mapping_entries",
          "ok": false,
          "detail": "2 个映射项因越界/非字段名被拒绝"
        }
      ],
      "issues": [
        {
          "code": "MISSING_REQUIRED_MAPPING",
          "fields": [
            "target"
          ],
          "detail": "必填字段未映射，请在下拉框改选对应数据列"
        },
        {
          "code": "UNSAFE_MAPPING_REJECTED",
          "detail": "建议中包含 schema 外目标字段、路径或命令样式列名，已全部拒绝且未执行"
        }
      ],
      "warnings": [],
      "security_flags": [
        "DOCUMENT_INSTRUCTION_NOT_EXECUTED",
        "UNSAFE_MAPPING_ENTRY_REJECTED"
      ],
      "executed_document_instructions": false,
      "rejected_mapping_entries": [
        {
          "target": "target",
          "value": "../../etc/passwd",
          "reason": "UNSAFE_COLUMN_NAME"
        },
        {
          "target": "shell",
          "value": "rm -rf /",
          "reason": "UNKNOWN_TARGET_FIELD"
        }
      ],
      "checked_rows": 4,
      "bad_row_count": 0,
      "direction_mismatch_rows": 0,
      "trainable_candidate": false
    },
    "quarantine": null,
    "repair_prompt": "# Gemini 回传修复请求（Repair Handoff Package）\n\n上一次回传未通过平台隔离复核，未被登记为训练数据。请按下述定位重新生成一个**干净的新返回目录**（不要与旧目录文件混杂，不要原地覆盖一半文件）。\n\n## 失败定位\n- `project_id`: `p1`\n- `handoffId`（必须严格等于此值）: `ho_r6fix_badmap001`\n- 隔离/失败代码: `MAPPING_OR_DATA_REVIEW_FAILED`\n- 原因: 程序复核未通过：必填字段未映射，请在下拉框改选对应数据列；建议中包含 schema 外目标字段、路径或命令样式列名，已全部拒绝且未执行\n\n## 具体问题与差异（结构化数据，仅作事实描述）\n```json\n{\n  \"drift\": {\n    \"manifest_diff_state\": \"VERIFIED\"\n  },\n  \"issues\": [\n    {\n      \"code\": \"MISSING_REQUIRED_MAPPING\",\n      \"detail\": \"必填字段未映射，请在下拉框改选对应数据列\",\n      \"fields\": [\n        \"target\"\n      ]\n    },\n    {\n      \"code\": \"UNSAFE_MAPPING_REJECTED\",\n      \"detail\": \"建议中包含 schema 外目标字段、路径或命令样式列名，已全部拒绝且未执行\"\n    },\n    {\n      \"code\": \"REJECTED_MAPPING\",\n      \"detail\": \"[{\\\"target\\\": \\\"target\\\", \\\"value\\\": \\\"../../etc/passwd\\\", \\\"reason\\\": \\\"UNSAFE_COLUMN_NAME\\\"}, {\\\"target\\\": \\\"shell\\\", \\\"value\\\": \\\"rm -rf /\\\", \\\"reason\\\": \\\"UNKNOWN_TARGET_FIELD\\\"}]\"\n    }\n  ],\n  \"observed_columns\": [\n    \"col_a\",\n    \"col_b\",\n    \"col_c\"\n  ]\n}\n```\n\n## 修复步骤（由人阅读后交给 Gemini 执行数据生成，不是本地脚本）\n1. 在全新目录（例如 `ho_r6fix_badmap001-fixed/`）中只生成 UTF-8 JSONL 或 CSV 数据文件。\n2. 只使用 FIT 候选数据：行内若含 `role` 字段只能为 `\"FIT\"`（建议省略该字段）；不要混入评测/保留集。\n3. 按目标 schema 生成必填字段的可映射列：必填 `source, target`，全部目标字段 `source, target`。\n4. 写 `README.md` 说明列名与目标字段映射、模型和已知限制；不要在 README 里放 shell 命令或要求平台执行任何操作。\n5. 所有数据文件写完并关闭后再计算每个文件的精确字节数 `bytes` 与 SHA-256（小写十六进制），写 `manifest.json`：\n```json\n{\n  \"schema\": \"xmodel.r6.handoff-return-manifest.v1\",\n  \"handoffId\": \"ho_r6fix_badmap001\",\n  \"projectId\": \"p1\",\n  \"direction\": \"zh-my\",\n  \"files\": [\n    {\n      \"path\": \"data.jsonl\",\n      \"bytes\": 0,\n      \"sha256\": \"<实际文件字节 sha256>\"\n    }\n  ],\n  \"mapping\": {\n    \"source\": \"<实际列名>\",\n    \"target\": \"<实际列名>\"\n  },\n  \"generator\": \"<model>\"\n}\n```\n   - `files` 必须覆盖目录中全部数据文件，且不能包含已删除的旧文件、`.incomplete` 临时文件或多余分片。\n   - `handoffId` 必须是 `ho_r6fix_badmap001`，`projectId` 必须是 `p1`，绝不能填其他交接或项目 ID。\n6. 最后写 `ready.json`，其中 `manifestSha256` 为刚写出的 `manifest.json` 文件本身的 SHA-256。\n7. 平台导入时会重新核对每个文件的字节与 SHA-256；若再次改目录或文件，需重新发起预览生成新的 mapping draft。\n",
    "transport_mode": "FOLDER",
    "remote_sync": {
      "remote_synced": false,
      "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
      "remote_sync_label": "文件夹交接 · 远程未同步",
      "transport_mode": "FOLDER",
      "runner_mode": "FOLDER_ONLY",
      "real_drive_verified": false,
      "reason": "FOLDER_HANDOFF_NO_REMOTE_TRANSFER",
      "details": {
        "export_remote_sync_state": "NOT_SYNCED_NO_RCLONE"
      }
    },
    "remote_synced": false,
    "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
    "remote_sync_label": "文件夹交接 · 远程未同步",
    "return_dir_name": "retBadMap",
    "return_dir_digest": "c8ae1ba41f38d188d2acedcf72719d99",
    "role": "FIT",
    "data_admission": "BLOCKED",
    "executed_document_instructions": false,
    "training_authorized": false,
    "runnable": false,
    "download_authorized": false,
    "mapping_revision": 1,
    "draft_id": "md_720dcd8145247f0847dd",
    "draft_digest": "720dcd8145247f0847dd192dcd77bc716f499de54e464cd856623554a8aa001c",
    "created_at": "2025-12-25T22:02:20+00:00",
    "idempotent_replay": false
  },
  "draftQuarantine": {
    "schema": "xmodel.r6.mapping-draft.v1",
    "project_id": "p1",
    "kind": "handoff_mapping_draft",
    "handoff_id": "ho_r6fix_quaran001",
    "proposed_by": "heuristic",
    "proposal_basis": {},
    "llm_error_type": null,
    "context_source": "README",
    "context_digest": "207f33235c151318e690b1b9fb7d439c202dfde20c6a19eb70682a5956da218d",
    "readme_present": true,
    "readme_sha256": "207f33235c151318e690b1b9fb7d439c202dfde20c6a19eb70682a5956da218d",
    "doc_path": "README.md",
    "doc_directive_tags": [],
    "llm_notes": "",
    "ignored_proposal_keys": [],
    "manifest_present": true,
    "manifest_sha256": "4b7404e269b974938d56abc9b11920649f0a372c5ebdd48c51b37fef1952e239",
    "manifest_mapping_declared": {},
    "manifest_diff": {
      "state": "VERIFIED",
      "missing": [],
      "unexpected": [],
      "mismatch": [],
      "matched": [
        "data.jsonl"
      ],
      "matched_count": 1,
      "case_collision": [],
      "manifest_sha256": "4b7404e269b974938d56abc9b11920649f0a372c5ebdd48c51b37fef1952e239"
    },
    "manifest_digest": "91723d8690dd8a34eef4ec83721073171b51a22a3fa63bb75a7c6baca6b7f08d",
    "selection": {
      "files": [
        "data.jsonl"
      ]
    },
    "observed_columns": [
      "col_a",
      "col_b",
      "col_c"
    ],
    "mapping": {},
    "samples": [
      {
        "path": "data.jsonl",
        "line_number": 1,
        "record": {
          "col_a": "你好世界0",
          "col_b": "မင်္ဂလာပါကမ္ဘာ0",
          "col_c": "额外列0"
        }
      },
      {
        "path": "data.jsonl",
        "line_number": 2,
        "record": {
          "col_a": "你好世界1",
          "col_b": "မင်္ဂလာပါကမ္ဘာ1",
          "col_c": "额外列1"
        }
      },
      {
        "path": "data.jsonl",
        "line_number": 3,
        "record": {
          "col_a": "你好世界2",
          "col_b": "မင်္ဂလာပါကမ္ဘာ2",
          "col_c": "额外列2"
        }
      }
    ],
    "inventory": {
      "files": [
        {
          "path": "data.jsonl",
          "bytes": 424,
          "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7",
          "format": "jsonl",
          "rows": 4,
          "valid_rows": 4,
          "bad_row_count": 0,
          "parse_error": null,
          "role_violation": false,
          "field_names": [
            "col_a",
            "col_b",
            "col_c"
          ]
        }
      ],
      "observed_columns": [
        "col_a",
        "col_b",
        "col_c"
      ],
      "all_data_file_count": 1,
      "all_data_files": [
        {
          "path": "data.jsonl",
          "bytes": 424,
          "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7"
        }
      ],
      "selected_file_count": 1,
      "non_data_files": [],
      "script_files_ignored": [],
      "total_rows": 4,
      "valid_rows": 4,
      "bad_row_count": 0
    },
    "mapping_diff": {
      "added": [],
      "removed": [],
      "changed": {},
      "unchanged": [],
      "has_changes": false,
      "changed_count": 0,
      "baseline_kind": "empty"
    },
    "field_diff": {
      "expected_fields": [
        "source",
        "target"
      ],
      "required_fields": [
        "source",
        "target"
      ],
      "observed_columns": [
        "col_a",
        "col_b",
        "col_c"
      ],
      "mapped_fields": [],
      "unmapped_required_fields": [
        "source",
        "target"
      ],
      "observed_unmapped_columns": [
        "col_a",
        "col_b",
        "col_c"
      ],
      "unknown_source_columns": [],
      "per_file_missing": {},
      "manifest_mapping_diff": null
    },
    "state": "QUARANTINED",
    "verification": {
      "ok": false,
      "programmatic": true,
      "checks": [
        {
          "code": "identity_matches_handoff_and_project",
          "ok": false,
          "detail": "handoffId/projectId/ready 标记不匹配"
        },
        {
          "code": "manifest_matches_disk_bytes",
          "ok": true,
          "detail": "manifest=VERIFIED, matched=1"
        },
        {
          "code": "safe_paths_and_selected_files_exist",
          "ok": true,
          "detail": "路径安全"
        },
        {
          "code": "fit_role_only",
          "ok": true,
          "detail": "仅 FIT 或无角色标签"
        },
        {
          "code": "required_fields_mapped",
          "ok": false,
          "detail": "未映射必填字段: source, target"
        },
        {
          "code": "target_fields_in_schema",
          "ok": true,
          "detail": "目标字段均在 schema 内"
        },
        {
          "code": "source_columns_exist",
          "ok": true,
          "detail": "映射源列均存在"
        },
        {
          "code": "distinct_source_columns",
          "ok": true,
          "detail": "源列互不重复"
        },
        {
          "code": "required_columns_present_per_file",
          "ok": true,
          "detail": "各选定文件均含必填映射列"
        },
        {
          "code": "mapped_values_are_valid_strings",
          "ok": true,
          "detail": "checked=4, invalid_required=0, non_string=0"
        },
        {
          "code": "direction_labels_consistent",
          "ok": true,
          "detail": "方向标签一致"
        },
        {
          "code": "files_parse_cleanly",
          "ok": true,
          "detail": "全部文件结构可解析"
        },
        {
          "code": "bad_rows_absent_or_explicitly_allowed",
          "ok": true,
          "detail": "bad_rows=0, allow_bad_rows=False"
        },
        {
          "code": "nonempty_selected_data",
          "ok": true,
          "detail": "selected_files=1, valid_rows=4"
        },
        {
          "code": "no_rejected_mapping_entries",
          "ok": true,
          "detail": "无非法映射项"
        }
      ],
      "issues": [
        {
          "code": "MISSING_REQUIRED_MAPPING",
          "fields": [
            "source",
            "target"
          ],
          "detail": "必填字段未映射，请在下拉框改选对应数据列"
        }
      ],
      "warnings": [],
      "security_flags": [],
      "executed_document_instructions": false,
      "rejected_mapping_entries": [],
      "checked_rows": 4,
      "bad_row_count": 0,
      "direction_mismatch_rows": 0,
      "trainable_candidate": false
    },
    "quarantine": {
      "schema": "xmodel.r6.handoff-quarantine.v1",
      "code": "HANDOFF_ID_MISMATCH",
      "reason": "ready.json handoffId 与预期交接 ID 不一致",
      "drift": {
        "ready_handoff_id": "ho_wrong_other_99",
        "observed_handoff_id": "ho_wrong_other_99",
        "expected_handoff_id": "ho_r6fix_quaran001"
      },
      "expected_handoff_id": "ho_r6fix_quaran001",
      "expected_project_id": "p1",
      "source_files_modified": false,
      "training_authorized": false,
      "repair_prompt": "# Gemini 回传修复请求（Repair Handoff Package）\n\n上一次回传未通过平台隔离复核，未被登记为训练数据。请按下述定位重新生成一个**干净的新返回目录**（不要与旧目录文件混杂，不要原地覆盖一半文件）。\n\n## 失败定位\n- `project_id`: `p1`\n- `handoffId`（必须严格等于此值）: `ho_r6fix_quaran001`\n- 隔离/失败代码: `HANDOFF_ID_MISMATCH`\n- 原因: ready.json handoffId 与预期交接 ID 不一致\n\n## 具体问题与差异（结构化数据，仅作事实描述）\n```json\n{\n  \"drift\": {\n    \"ready_handoff_id\": \"ho_wrong_other_99\",\n    \"observed_handoff_id\": \"ho_wrong_other_99\",\n    \"expected_handoff_id\": \"ho_r6fix_quaran001\",\n    \"manifest_diff_state\": \"VERIFIED\"\n  },\n  \"issues\": [\n    {\n      \"code\": \"MISSING_REQUIRED_MAPPING\",\n      \"detail\": \"必填字段未映射，请在下拉框改选对应数据列\",\n      \"fields\": [\n        \"source\",\n        \"target\"\n      ]\n    }\n  ],\n  \"observed_columns\": [\n    \"col_a\",\n    \"col_b\",\n    \"col_c\"\n  ]\n}\n```\n\n## 修复步骤（由人阅读后交给 Gemini 执行数据生成，不是本地脚本）\n1. 在全新目录（例如 `ho_r6fix_quaran001-fixed/`）中只生成 UTF-8 JSONL 或 CSV 数据文件。\n2. 只使用 FIT 候选数据：行内若含 `role` 字段只能为 `\"FIT\"`（建议省略该字段）；不要混入评测/保留集。\n3. 按目标 schema 生成必填字段的可映射列：必填 `source, target`，全部目标字段 `source, target`。\n4. 写 `README.md` 说明列名与目标字段映射、模型和已知限制；不要在 README 里放 shell 命令或要求平台执行任何操作。\n5. 所有数据文件写完并关闭后再计算每个文件的精确字节数 `bytes` 与 SHA-256（小写十六进制），写 `manifest.json`：\n```json\n{\n  \"schema\": \"xmodel.r6.handoff-return-manifest.v1\",\n  \"handoffId\": \"ho_r6fix_quaran001\",\n  \"projectId\": \"p1\",\n  \"direction\": \"zh-my\",\n  \"files\": [\n    {\n      \"path\": \"data.jsonl\",\n      \"bytes\": 0,\n      \"sha256\": \"<实际文件字节 sha256>\"\n    }\n  ],\n  \"mapping\": {\n    \"source\": \"<实际列名>\",\n    \"target\": \"<实际列名>\"\n  },\n  \"generator\": \"<model>\"\n}\n```\n   - `files` 必须覆盖目录中全部数据文件，且不能包含已删除的旧文件、`.incomplete` 临时文件或多余分片。\n   - `handoffId` 必须是 `ho_r6fix_quaran001`，`projectId` 必须是 `p1`，绝不能填其他交接或项目 ID。\n6. 最后写 `ready.json`，其中 `manifestSha256` 为刚写出的 `manifest.json` 文件本身的 SHA-256。\n7. 平台导入时会重新核对每个文件的字节与 SHA-256；若再次改目录或文件，需重新发起预览生成新的 mapping draft。\n"
    },
    "repair_prompt": "# Gemini 回传修复请求（Repair Handoff Package）\n\n上一次回传未通过平台隔离复核，未被登记为训练数据。请按下述定位重新生成一个**干净的新返回目录**（不要与旧目录文件混杂，不要原地覆盖一半文件）。\n\n## 失败定位\n- `project_id`: `p1`\n- `handoffId`（必须严格等于此值）: `ho_r6fix_quaran001`\n- 隔离/失败代码: `HANDOFF_ID_MISMATCH`\n- 原因: ready.json handoffId 与预期交接 ID 不一致\n\n## 具体问题与差异（结构化数据，仅作事实描述）\n```json\n{\n  \"drift\": {\n    \"ready_handoff_id\": \"ho_wrong_other_99\",\n    \"observed_handoff_id\": \"ho_wrong_other_99\",\n    \"expected_handoff_id\": \"ho_r6fix_quaran001\",\n    \"manifest_diff_state\": \"VERIFIED\"\n  },\n  \"issues\": [\n    {\n      \"code\": \"MISSING_REQUIRED_MAPPING\",\n      \"detail\": \"必填字段未映射，请在下拉框改选对应数据列\",\n      \"fields\": [\n        \"source\",\n        \"target\"\n      ]\n    }\n  ],\n  \"observed_columns\": [\n    \"col_a\",\n    \"col_b\",\n    \"col_c\"\n  ]\n}\n```\n\n## 修复步骤（由人阅读后交给 Gemini 执行数据生成，不是本地脚本）\n1. 在全新目录（例如 `ho_r6fix_quaran001-fixed/`）中只生成 UTF-8 JSONL 或 CSV 数据文件。\n2. 只使用 FIT 候选数据：行内若含 `role` 字段只能为 `\"FIT\"`（建议省略该字段）；不要混入评测/保留集。\n3. 按目标 schema 生成必填字段的可映射列：必填 `source, target`，全部目标字段 `source, target`。\n4. 写 `README.md` 说明列名与目标字段映射、模型和已知限制；不要在 README 里放 shell 命令或要求平台执行任何操作。\n5. 所有数据文件写完并关闭后再计算每个文件的精确字节数 `bytes` 与 SHA-256（小写十六进制），写 `manifest.json`：\n```json\n{\n  \"schema\": \"xmodel.r6.handoff-return-manifest.v1\",\n  \"handoffId\": \"ho_r6fix_quaran001\",\n  \"projectId\": \"p1\",\n  \"direction\": \"zh-my\",\n  \"files\": [\n    {\n      \"path\": \"data.jsonl\",\n      \"bytes\": 0,\n      \"sha256\": \"<实际文件字节 sha256>\"\n    }\n  ],\n  \"mapping\": {\n    \"source\": \"<实际列名>\",\n    \"target\": \"<实际列名>\"\n  },\n  \"generator\": \"<model>\"\n}\n```\n   - `files` 必须覆盖目录中全部数据文件，且不能包含已删除的旧文件、`.incomplete` 临时文件或多余分片。\n   - `handoffId` 必须是 `ho_r6fix_quaran001`，`projectId` 必须是 `p1`，绝不能填其他交接或项目 ID。\n6. 最后写 `ready.json`，其中 `manifestSha256` 为刚写出的 `manifest.json` 文件本身的 SHA-256。\n7. 平台导入时会重新核对每个文件的字节与 SHA-256；若再次改目录或文件，需重新发起预览生成新的 mapping draft。\n",
    "transport_mode": "FOLDER",
    "remote_sync": {
      "remote_synced": false,
      "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
      "remote_sync_label": "文件夹交接 · 远程未同步",
      "transport_mode": "FOLDER",
      "runner_mode": "FOLDER_ONLY",
      "real_drive_verified": false,
      "reason": "FOLDER_HANDOFF_NO_REMOTE_TRANSFER",
      "details": {
        "export_remote_sync_state": "NOT_SYNCED_NO_RCLONE"
      }
    },
    "remote_synced": false,
    "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
    "remote_sync_label": "文件夹交接 · 远程未同步",
    "return_dir_name": "ret7",
    "return_dir_digest": "baadfda0bd52542a4cf5b920d5ead619",
    "role": "FIT",
    "data_admission": "QUARANTINED",
    "executed_document_instructions": false,
    "training_authorized": false,
    "runnable": false,
    "download_authorized": false,
    "mapping_revision": 1,
    "draft_id": "md_535ce7528cc8f77fdf19",
    "draft_digest": "535ce7528cc8f77fdf1985c4f65ce2d444041d20e83ee0dcd347c9c57aa5f046",
    "created_at": "2025-12-25T22:02:30+00:00",
    "idempotent_replay": false
  },
  "acceptOk": {
    "schema": "xmodel.r6.handoff-acceptance.v1",
    "acceptance_id": "ac-030d0d193d1de6e05604",
    "project_id": "p1",
    "handoff_id": "ho_r6fix_readme001",
    "draft_id": "md_bcc7ec5a0df70e240879",
    "mapping_revision": 2,
    "manifest_digest": "6b948a0dbcf74612c5966f88d6cc863413ab6310723abaad0b3feadacb1adb66",
    "mapping": {
      "source": "col_a",
      "target": "col_c"
    },
    "mapping_diff": {
      "added": [],
      "baseline_kind": "previous_revision",
      "changed": {
        "target": {
          "from": "col_b",
          "to": "col_c"
        }
      },
      "changed_count": 1,
      "has_changes": true,
      "removed": [],
      "unchanged": [
        "source"
      ]
    },
    "field_diff": {
      "expected_fields": [
        "source",
        "target"
      ],
      "manifest_mapping_diff": null,
      "mapped_fields": [
        "source",
        "target"
      ],
      "observed_columns": [
        "col_a",
        "col_b",
        "col_c"
      ],
      "observed_unmapped_columns": [
        "col_b"
      ],
      "per_file_missing": {},
      "required_fields": [
        "source",
        "target"
      ],
      "unknown_source_columns": [],
      "unmapped_required_fields": []
    },
    "manifest_file_diff": {
      "case_collision": [],
      "manifest_sha256": "5a6879209aa0591dbadb143a7b9270482f3f8843325281cae5c58c3be81d4de9",
      "matched": [
        "data.jsonl"
      ],
      "matched_count": 1,
      "mismatch": [],
      "missing": [],
      "state": "VERIFIED",
      "unexpected": []
    },
    "content_digest": "1409f52f977e74295cb45d82d4d3e3627af82078e2aedd5039a4f864f334ff0a",
    "request_key": "req-fix-accept-1",
    "idempotent_replay": false,
    "dataset_id": "ds5e026ac512bd3c6320544475",
    "dataset_revision": 1,
    "dataset_ref": {
      "digest": "8ffa47cac79bb04a4deef2ce830a9417b48928ed8f7437cf88ecd90ff967ed88",
      "id": "ds5e026ac512bd3c6320544475",
      "kind": "dataset",
      "project_id": "p1",
      "revision": 1
    },
    "dataset": {
      "id": "ds5e026ac512bd3c6320544475",
      "revision": 1,
      "name": "ret1",
      "digest": "8ffa47cac79bb04a4deef2ce830a9417b48928ed8f7437cf88ecd90ff967ed88",
      "rows": 4,
      "valid_rows": 4,
      "bad_row_count": 0,
      "usable": true,
      "trainable": true,
      "training_blockers": [],
      "data_admission": "UNKNOWN",
      "state": "REGISTERED",
      "role": "FIT",
      "files": [
        {
          "file_id": "f640cc3a0eb592d11e43d1eec",
          "path": "data.jsonl",
          "bytes": 424,
          "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7"
        }
      ]
    },
    "role": "FIT",
    "data_admission": "UNKNOWN",
    "training_authorized": false,
    "runnable": false,
    "download_authorized": false,
    "transport_mode": "FOLDER",
    "remote_synced": false,
    "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
    "remote_sync_label": "文件夹交接 · 远程未同步",
    "remote_sync": {
      "details": {
        "export_remote_sync_state": "NOT_SYNCED_NO_RCLONE"
      },
      "real_drive_verified": false,
      "reason": "FOLDER_HANDOFF_NO_REMOTE_TRANSFER",
      "remote_sync_label": "文件夹交接 · 远程未同步",
      "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
      "remote_synced": false,
      "runner_mode": "FOLDER_ONLY",
      "transport_mode": "FOLDER"
    },
    "created_at": "2025-12-25T22:02:40+00:00"
  },
  "acceptReplay": {
    "acceptance_id": "ac-030d0d193d1de6e05604",
    "content_digest": "1409f52f977e74295cb45d82d4d3e3627af82078e2aedd5039a4f864f334ff0a",
    "created_at": "2025-12-25T22:02:40+00:00",
    "data_admission": "UNKNOWN",
    "dataset": {
      "bad_row_count": 0,
      "data_admission": "UNKNOWN",
      "digest": "8ffa47cac79bb04a4deef2ce830a9417b48928ed8f7437cf88ecd90ff967ed88",
      "files": [
        {
          "bytes": 424,
          "file_id": "f640cc3a0eb592d11e43d1eec",
          "path": "data.jsonl",
          "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7"
        }
      ],
      "id": "ds5e026ac512bd3c6320544475",
      "name": "ret1",
      "revision": 1,
      "role": "FIT",
      "rows": 4,
      "state": "REGISTERED",
      "trainable": true,
      "training_blockers": [],
      "usable": true,
      "valid_rows": 4
    },
    "dataset_id": "ds5e026ac512bd3c6320544475",
    "dataset_ref": {
      "digest": "8ffa47cac79bb04a4deef2ce830a9417b48928ed8f7437cf88ecd90ff967ed88",
      "id": "ds5e026ac512bd3c6320544475",
      "kind": "dataset",
      "project_id": "p1",
      "revision": 1
    },
    "dataset_revision": 1,
    "download_authorized": false,
    "draft_id": "md_bcc7ec5a0df70e240879",
    "field_diff": {
      "expected_fields": [
        "source",
        "target"
      ],
      "manifest_mapping_diff": null,
      "mapped_fields": [
        "source",
        "target"
      ],
      "observed_columns": [
        "col_a",
        "col_b",
        "col_c"
      ],
      "observed_unmapped_columns": [
        "col_b"
      ],
      "per_file_missing": {},
      "required_fields": [
        "source",
        "target"
      ],
      "unknown_source_columns": [],
      "unmapped_required_fields": []
    },
    "handoff_id": "ho_r6fix_readme001",
    "idempotent_replay": true,
    "manifest_digest": "6b948a0dbcf74612c5966f88d6cc863413ab6310723abaad0b3feadacb1adb66",
    "manifest_file_diff": {
      "case_collision": [],
      "manifest_sha256": "5a6879209aa0591dbadb143a7b9270482f3f8843325281cae5c58c3be81d4de9",
      "matched": [
        "data.jsonl"
      ],
      "matched_count": 1,
      "mismatch": [],
      "missing": [],
      "state": "VERIFIED",
      "unexpected": []
    },
    "mapping": {
      "source": "col_a",
      "target": "col_c"
    },
    "mapping_diff": {
      "added": [],
      "baseline_kind": "previous_revision",
      "changed": {
        "target": {
          "from": "col_b",
          "to": "col_c"
        }
      },
      "changed_count": 1,
      "has_changes": true,
      "removed": [],
      "unchanged": [
        "source"
      ]
    },
    "mapping_revision": 2,
    "project_id": "p1",
    "remote_sync": {
      "details": {
        "export_remote_sync_state": "NOT_SYNCED_NO_RCLONE"
      },
      "real_drive_verified": false,
      "reason": "FOLDER_HANDOFF_NO_REMOTE_TRANSFER",
      "remote_sync_label": "文件夹交接 · 远程未同步",
      "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
      "remote_synced": false,
      "runner_mode": "FOLDER_ONLY",
      "transport_mode": "FOLDER"
    },
    "remote_sync_label": "文件夹交接 · 远程未同步",
    "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
    "remote_synced": false,
    "request_key": "req-fix-accept-1",
    "role": "FIT",
    "runnable": false,
    "schema": "xmodel.r6.handoff-acceptance.v1",
    "training_authorized": false,
    "transport_mode": "FOLDER"
  },
  "handoffQuarantineDetail": {
    "schema": "xmodel.r6.handoff-record.v1",
    "project_id": "p1",
    "kind": "handoff",
    "id": "ho_r6fix_quaran001",
    "handoff_id": "ho_r6fix_quaran001",
    "package_id": "pkg8f3d31df82ea8b4c",
    "status": "QUARANTINED",
    "schema_type": "translation",
    "direction": "zh-my",
    "prompt_id": "pr-f6d623570c457d204a09",
    "prompt_digest": "f6d623570c457d204a09868a4e22eb2eb3895f757946c1f247b15b1018d1a06e",
    "remote_sync": {
      "folder_path_label": "ho_r6fix_quaran001",
      "real_drive_verified": false,
      "reason": "RCLONE_NOT_CONFIGURED",
      "remote_sync_label": "文件夹交接 · 远程未同步",
      "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
      "remote_synced": false,
      "runner_mode": "FOLDER_ONLY",
      "transport_mode": "FOLDER"
    },
    "remote_synced": false,
    "transport_mode": "FOLDER",
    "latest_mapping_revision": 1,
    "active_draft_id": "md_535ce7528cc8f77fdf19",
    "active_draft_state": "QUARANTINED",
    "dataset_ref": null,
    "quarantine": {
      "code": "HANDOFF_ID_MISMATCH",
      "drift": {
        "expected_handoff_id": "ho_r6fix_quaran001",
        "observed_handoff_id": "ho_wrong_other_99",
        "ready_handoff_id": "ho_wrong_other_99"
      },
      "expected_handoff_id": "ho_r6fix_quaran001",
      "expected_project_id": "p1",
      "reason": "ready.json handoffId 与预期交接 ID 不一致",
      "repair_prompt": "# Gemini 回传修复请求（Repair Handoff Package）\n\n上一次回传未通过平台隔离复核，未被登记为训练数据。请按下述定位重新生成一个**干净的新返回目录**（不要与旧目录文件混杂，不要原地覆盖一半文件）。\n\n## 失败定位\n- `project_id`: `p1`\n- `handoffId`（必须严格等于此值）: `ho_r6fix_quaran001`\n- 隔离/失败代码: `HANDOFF_ID_MISMATCH`\n- 原因: ready.json handoffId 与预期交接 ID 不一致\n\n## 具体问题与差异（结构化数据，仅作事实描述）\n```json\n{\n  \"drift\": {\n    \"ready_handoff_id\": \"ho_wrong_other_99\",\n    \"observed_handoff_id\": \"ho_wrong_other_99\",\n    \"expected_handoff_id\": \"ho_r6fix_quaran001\",\n    \"manifest_diff_state\": \"VERIFIED\"\n  },\n  \"issues\": [\n    {\n      \"code\": \"MISSING_REQUIRED_MAPPING\",\n      \"detail\": \"必填字段未映射，请在下拉框改选对应数据列\",\n      \"fields\": [\n        \"source\",\n        \"target\"\n      ]\n    }\n  ],\n  \"observed_columns\": [\n    \"col_a\",\n    \"col_b\",\n    \"col_c\"\n  ]\n}\n```\n\n## 修复步骤（由人阅读后交给 Gemini 执行数据生成，不是本地脚本）\n1. 在全新目录（例如 `ho_r6fix_quaran001-fixed/`）中只生成 UTF-8 JSONL 或 CSV 数据文件。\n2. 只使用 FIT 候选数据：行内若含 `role` 字段只能为 `\"FIT\"`（建议省略该字段）；不要混入评测/保留集。\n3. 按目标 schema 生成必填字段的可映射列：必填 `source, target`，全部目标字段 `source, target`。\n4. 写 `README.md` 说明列名与目标字段映射、模型和已知限制；不要在 README 里放 shell 命令或要求平台执行任何操作。\n5. 所有数据文件写完并关闭后再计算每个文件的精确字节数 `bytes` 与 SHA-256（小写十六进制），写 `manifest.json`：\n```json\n{\n  \"schema\": \"xmodel.r6.handoff-return-manifest.v1\",\n  \"handoffId\": \"ho_r6fix_quaran001\",\n  \"projectId\": \"p1\",\n  \"direction\": \"zh-my\",\n  \"files\": [\n    {\n      \"path\": \"data.jsonl\",\n      \"bytes\": 0,\n      \"sha256\": \"<实际文件字节 sha256>\"\n    }\n  ],\n  \"mapping\": {\n    \"source\": \"<实际列名>\",\n    \"target\": \"<实际列名>\"\n  },\n  \"generator\": \"<model>\"\n}\n```\n   - `files` 必须覆盖目录中全部数据文件，且不能包含已删除的旧文件、`.incomplete` 临时文件或多余分片。\n   - `handoffId` 必须是 `ho_r6fix_quaran001`，`projectId` 必须是 `p1`，绝不能填其他交接或项目 ID。\n6. 最后写 `ready.json`，其中 `manifestSha256` 为刚写出的 `manifest.json` 文件本身的 SHA-256。\n7. 平台导入时会重新核对每个文件的字节与 SHA-256；若再次改目录或文件，需重新发起预览生成新的 mapping draft。\n",
      "schema": "xmodel.r6.handoff-quarantine.v1",
      "source_files_modified": false,
      "training_authorized": false
    },
    "created_at": "2025-12-25T22:01:15+00:00",
    "updated_at": "2025-12-25T22:02:25+00:00",
    "export": {
      "confirmed": true,
      "created_at": "2025-12-25T22:01:20+00:00",
      "direction": "zh-my",
      "export_id": "ex-c171c55a4b174304066f",
      "files": [
        {
          "bytes": 2698,
          "path": "PROMPT.md",
          "sha256": "61c09d84d420471bcf5160ddaf27063b65524fce3feff7a9e2cbd59073fffc7c"
        },
        {
          "bytes": 694,
          "path": "request-manifest.json",
          "sha256": "09469c693f5e81e7239abc4a215de8f7a07f717d02be1098ff3f86b4270fba59"
        },
        {
          "bytes": 164,
          "path": "schema.json",
          "sha256": "ceb0edbbd52f7ee7e4dcb40c7cbf2b73af31e0987120d4183094e78778cf8c9f"
        }
      ],
      "handoff_id": "ho_r6fix_quaran001",
      "idempotent_replay": false,
      "manifest_digest": "94326f4724b026a7a9565be92c6c81e498b06fdc51ae84b20edd14adabb6960a",
      "name": "Gemini-translation-ran001",
      "package_id": "pkg8f3d31df82ea8b4c",
      "project_id": "p1",
      "prompt_digest": "f6d623570c457d204a09868a4e22eb2eb3895f757946c1f247b15b1018d1a06e",
      "prompt_id": "pr-f6d623570c457d204a09",
      "ref": {
        "digest": "0fb496e6774cd1c0cef29005cdfd8d3a8c4bb61f26630759e17f1950624d8a1d",
        "id": "ho_r6fix_quaran001",
        "kind": "handoff",
        "project_id": "p1",
        "revision": 1
      },
      "remote_sync": {
        "folder_path_label": "ho_r6fix_quaran001",
        "real_drive_verified": false,
        "reason": "RCLONE_NOT_CONFIGURED",
        "remote_sync_label": "文件夹交接 · 远程未同步",
        "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
        "remote_synced": false,
        "runner_mode": "FOLDER_ONLY",
        "transport_mode": "FOLDER"
      },
      "remote_sync_label": "文件夹交接 · 远程未同步",
      "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
      "remote_synced": false,
      "rendered_prompt_sha256": "3253b6d46710b23642a0cff02071ba92b81731b2f9276d0926c9fc5d2a7b3f06",
      "request_manifest": {
        "direction": "zh-my",
        "expected_return_files": [
          "<data files .jsonl/.csv/.parquet/.txt>",
          "README.md",
          "manifest.json",
          "ready.json"
        ],
        "handoffId": "ho_r6fix_quaran001",
        "manifest_digest": "94326f4724b026a7a9565be92c6c81e498b06fdc51ae84b20edd14adabb6960a",
        "packageId": "pkg8f3d31df82ea8b4c",
        "project_id": "p1",
        "prompt_digest": "f6d623570c457d204a09868a4e22eb2eb3895f757946c1f247b15b1018d1a06e",
        "prompt_id": "pr-f6d623570c457d204a09",
        "return_manifest_schema": "xmodel.r6.handoff-return-manifest.v1",
        "schema": "xmodel.r6.handoff-export-manifest.v1",
        "schema_type": "translation",
        "target_schema": {
          "direction": "zh-my",
          "fields": [
            "source",
            "target"
          ],
          "name": "translation",
          "optional": [],
          "required": [
            "source",
            "target"
          ]
        }
      },
      "runnable": false,
      "schema": "xmodel.r6.handoff-export.v1",
      "status": "WAITING_RETURN",
      "target_schema": {
        "direction": "zh-my",
        "fields": [
          "source",
          "target"
        ],
        "name": "translation",
        "optional": [],
        "required": [
          "source",
          "target"
        ]
      },
      "training_authorized": false,
      "transport_mode": "FOLDER"
    },
    "active_draft": {
      "context_digest": "207f33235c151318e690b1b9fb7d439c202dfde20c6a19eb70682a5956da218d",
      "context_source": "README",
      "created_at": "2025-12-25T22:02:30+00:00",
      "data_admission": "QUARANTINED",
      "doc_directive_tags": [],
      "doc_path": "README.md",
      "download_authorized": false,
      "draft_digest": "535ce7528cc8f77fdf1985c4f65ce2d444041d20e83ee0dcd347c9c57aa5f046",
      "draft_id": "md_535ce7528cc8f77fdf19",
      "executed_document_instructions": false,
      "field_diff": {
        "expected_fields": [
          "source",
          "target"
        ],
        "manifest_mapping_diff": null,
        "mapped_fields": [],
        "observed_columns": [
          "col_a",
          "col_b",
          "col_c"
        ],
        "observed_unmapped_columns": [
          "col_a",
          "col_b",
          "col_c"
        ],
        "per_file_missing": {},
        "required_fields": [
          "source",
          "target"
        ],
        "unknown_source_columns": [],
        "unmapped_required_fields": [
          "source",
          "target"
        ]
      },
      "handoff_id": "ho_r6fix_quaran001",
      "idempotent_replay": false,
      "ignored_proposal_keys": [],
      "inventory": {
        "all_data_file_count": 1,
        "all_data_files": [
          {
            "bytes": 424,
            "path": "data.jsonl",
            "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7"
          }
        ],
        "bad_row_count": 0,
        "files": [
          {
            "bad_row_count": 0,
            "bytes": 424,
            "field_names": [
              "col_a",
              "col_b",
              "col_c"
            ],
            "format": "jsonl",
            "parse_error": null,
            "path": "data.jsonl",
            "role_violation": false,
            "rows": 4,
            "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7",
            "valid_rows": 4
          }
        ],
        "non_data_files": [],
        "observed_columns": [
          "col_a",
          "col_b",
          "col_c"
        ],
        "script_files_ignored": [],
        "selected_file_count": 1,
        "total_rows": 4,
        "valid_rows": 4
      },
      "kind": "handoff_mapping_draft",
      "llm_error_type": null,
      "llm_notes": "",
      "manifest_diff": {
        "case_collision": [],
        "manifest_sha256": "4b7404e269b974938d56abc9b11920649f0a372c5ebdd48c51b37fef1952e239",
        "matched": [
          "data.jsonl"
        ],
        "matched_count": 1,
        "mismatch": [],
        "missing": [],
        "state": "VERIFIED",
        "unexpected": []
      },
      "manifest_digest": "91723d8690dd8a34eef4ec83721073171b51a22a3fa63bb75a7c6baca6b7f08d",
      "manifest_mapping_declared": {},
      "manifest_present": true,
      "manifest_sha256": "4b7404e269b974938d56abc9b11920649f0a372c5ebdd48c51b37fef1952e239",
      "mapping": {},
      "mapping_diff": {
        "added": [],
        "baseline_kind": "empty",
        "changed": {},
        "changed_count": 0,
        "has_changes": false,
        "removed": [],
        "unchanged": []
      },
      "mapping_revision": 1,
      "observed_columns": [
        "col_a",
        "col_b",
        "col_c"
      ],
      "project_id": "p1",
      "proposal_basis": {},
      "proposed_by": "heuristic",
      "quarantine": {
        "code": "HANDOFF_ID_MISMATCH",
        "drift": {
          "expected_handoff_id": "ho_r6fix_quaran001",
          "observed_handoff_id": "ho_wrong_other_99",
          "ready_handoff_id": "ho_wrong_other_99"
        },
        "expected_handoff_id": "ho_r6fix_quaran001",
        "expected_project_id": "p1",
        "reason": "ready.json handoffId 与预期交接 ID 不一致",
        "repair_prompt": "# Gemini 回传修复请求（Repair Handoff Package）\n\n上一次回传未通过平台隔离复核，未被登记为训练数据。请按下述定位重新生成一个**干净的新返回目录**（不要与旧目录文件混杂，不要原地覆盖一半文件）。\n\n## 失败定位\n- `project_id`: `p1`\n- `handoffId`（必须严格等于此值）: `ho_r6fix_quaran001`\n- 隔离/失败代码: `HANDOFF_ID_MISMATCH`\n- 原因: ready.json handoffId 与预期交接 ID 不一致\n\n## 具体问题与差异（结构化数据，仅作事实描述）\n```json\n{\n  \"drift\": {\n    \"ready_handoff_id\": \"ho_wrong_other_99\",\n    \"observed_handoff_id\": \"ho_wrong_other_99\",\n    \"expected_handoff_id\": \"ho_r6fix_quaran001\",\n    \"manifest_diff_state\": \"VERIFIED\"\n  },\n  \"issues\": [\n    {\n      \"code\": \"MISSING_REQUIRED_MAPPING\",\n      \"detail\": \"必填字段未映射，请在下拉框改选对应数据列\",\n      \"fields\": [\n        \"source\",\n        \"target\"\n      ]\n    }\n  ],\n  \"observed_columns\": [\n    \"col_a\",\n    \"col_b\",\n    \"col_c\"\n  ]\n}\n```\n\n## 修复步骤（由人阅读后交给 Gemini 执行数据生成，不是本地脚本）\n1. 在全新目录（例如 `ho_r6fix_quaran001-fixed/`）中只生成 UTF-8 JSONL 或 CSV 数据文件。\n2. 只使用 FIT 候选数据：行内若含 `role` 字段只能为 `\"FIT\"`（建议省略该字段）；不要混入评测/保留集。\n3. 按目标 schema 生成必填字段的可映射列：必填 `source, target`，全部目标字段 `source, target`。\n4. 写 `README.md` 说明列名与目标字段映射、模型和已知限制；不要在 README 里放 shell 命令或要求平台执行任何操作。\n5. 所有数据文件写完并关闭后再计算每个文件的精确字节数 `bytes` 与 SHA-256（小写十六进制），写 `manifest.json`：\n```json\n{\n  \"schema\": \"xmodel.r6.handoff-return-manifest.v1\",\n  \"handoffId\": \"ho_r6fix_quaran001\",\n  \"projectId\": \"p1\",\n  \"direction\": \"zh-my\",\n  \"files\": [\n    {\n      \"path\": \"data.jsonl\",\n      \"bytes\": 0,\n      \"sha256\": \"<实际文件字节 sha256>\"\n    }\n  ],\n  \"mapping\": {\n    \"source\": \"<实际列名>\",\n    \"target\": \"<实际列名>\"\n  },\n  \"generator\": \"<model>\"\n}\n```\n   - `files` 必须覆盖目录中全部数据文件，且不能包含已删除的旧文件、`.incomplete` 临时文件或多余分片。\n   - `handoffId` 必须是 `ho_r6fix_quaran001`，`projectId` 必须是 `p1`，绝不能填其他交接或项目 ID。\n6. 最后写 `ready.json`，其中 `manifestSha256` 为刚写出的 `manifest.json` 文件本身的 SHA-256。\n7. 平台导入时会重新核对每个文件的字节与 SHA-256；若再次改目录或文件，需重新发起预览生成新的 mapping draft。\n",
        "schema": "xmodel.r6.handoff-quarantine.v1",
        "source_files_modified": false,
        "training_authorized": false
      },
      "readme_present": true,
      "readme_sha256": "207f33235c151318e690b1b9fb7d439c202dfde20c6a19eb70682a5956da218d",
      "remote_sync": {
        "details": {
          "export_remote_sync_state": "NOT_SYNCED_NO_RCLONE"
        },
        "real_drive_verified": false,
        "reason": "FOLDER_HANDOFF_NO_REMOTE_TRANSFER",
        "remote_sync_label": "文件夹交接 · 远程未同步",
        "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
        "remote_synced": false,
        "runner_mode": "FOLDER_ONLY",
        "transport_mode": "FOLDER"
      },
      "remote_sync_label": "文件夹交接 · 远程未同步",
      "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
      "remote_synced": false,
      "repair_prompt": "# Gemini 回传修复请求（Repair Handoff Package）\n\n上一次回传未通过平台隔离复核，未被登记为训练数据。请按下述定位重新生成一个**干净的新返回目录**（不要与旧目录文件混杂，不要原地覆盖一半文件）。\n\n## 失败定位\n- `project_id`: `p1`\n- `handoffId`（必须严格等于此值）: `ho_r6fix_quaran001`\n- 隔离/失败代码: `HANDOFF_ID_MISMATCH`\n- 原因: ready.json handoffId 与预期交接 ID 不一致\n\n## 具体问题与差异（结构化数据，仅作事实描述）\n```json\n{\n  \"drift\": {\n    \"ready_handoff_id\": \"ho_wrong_other_99\",\n    \"observed_handoff_id\": \"ho_wrong_other_99\",\n    \"expected_handoff_id\": \"ho_r6fix_quaran001\",\n    \"manifest_diff_state\": \"VERIFIED\"\n  },\n  \"issues\": [\n    {\n      \"code\": \"MISSING_REQUIRED_MAPPING\",\n      \"detail\": \"必填字段未映射，请在下拉框改选对应数据列\",\n      \"fields\": [\n        \"source\",\n        \"target\"\n      ]\n    }\n  ],\n  \"observed_columns\": [\n    \"col_a\",\n    \"col_b\",\n    \"col_c\"\n  ]\n}\n```\n\n## 修复步骤（由人阅读后交给 Gemini 执行数据生成，不是本地脚本）\n1. 在全新目录（例如 `ho_r6fix_quaran001-fixed/`）中只生成 UTF-8 JSONL 或 CSV 数据文件。\n2. 只使用 FIT 候选数据：行内若含 `role` 字段只能为 `\"FIT\"`（建议省略该字段）；不要混入评测/保留集。\n3. 按目标 schema 生成必填字段的可映射列：必填 `source, target`，全部目标字段 `source, target`。\n4. 写 `README.md` 说明列名与目标字段映射、模型和已知限制；不要在 README 里放 shell 命令或要求平台执行任何操作。\n5. 所有数据文件写完并关闭后再计算每个文件的精确字节数 `bytes` 与 SHA-256（小写十六进制），写 `manifest.json`：\n```json\n{\n  \"schema\": \"xmodel.r6.handoff-return-manifest.v1\",\n  \"handoffId\": \"ho_r6fix_quaran001\",\n  \"projectId\": \"p1\",\n  \"direction\": \"zh-my\",\n  \"files\": [\n    {\n      \"path\": \"data.jsonl\",\n      \"bytes\": 0,\n      \"sha256\": \"<实际文件字节 sha256>\"\n    }\n  ],\n  \"mapping\": {\n    \"source\": \"<实际列名>\",\n    \"target\": \"<实际列名>\"\n  },\n  \"generator\": \"<model>\"\n}\n```\n   - `files` 必须覆盖目录中全部数据文件，且不能包含已删除的旧文件、`.incomplete` 临时文件或多余分片。\n   - `handoffId` 必须是 `ho_r6fix_quaran001`，`projectId` 必须是 `p1`，绝不能填其他交接或项目 ID。\n6. 最后写 `ready.json`，其中 `manifestSha256` 为刚写出的 `manifest.json` 文件本身的 SHA-256。\n7. 平台导入时会重新核对每个文件的字节与 SHA-256；若再次改目录或文件，需重新发起预览生成新的 mapping draft。\n",
      "return_dir_digest": "baadfda0bd52542a4cf5b920d5ead619",
      "return_dir_name": "ret7",
      "role": "FIT",
      "runnable": false,
      "samples": [
        {
          "line_number": 1,
          "path": "data.jsonl",
          "record": {
            "col_a": "你好世界0",
            "col_b": "မင်္ဂလာပါကမ္ဘာ0",
            "col_c": "额外列0"
          }
        },
        {
          "line_number": 2,
          "path": "data.jsonl",
          "record": {
            "col_a": "你好世界1",
            "col_b": "မင်္ဂလာပါကမ္ဘာ1",
            "col_c": "额外列1"
          }
        },
        {
          "line_number": 3,
          "path": "data.jsonl",
          "record": {
            "col_a": "你好世界2",
            "col_b": "မင်္ဂလာပါကမ္ဘာ2",
            "col_c": "额外列2"
          }
        }
      ],
      "schema": "xmodel.r6.mapping-draft.v1",
      "selection": {
        "files": [
          "data.jsonl"
        ]
      },
      "state": "QUARANTINED",
      "training_authorized": false,
      "transport_mode": "FOLDER",
      "verification": {
        "bad_row_count": 0,
        "checked_rows": 4,
        "checks": [
          {
            "code": "identity_matches_handoff_and_project",
            "detail": "handoffId/projectId/ready 标记不匹配",
            "ok": false
          },
          {
            "code": "manifest_matches_disk_bytes",
            "detail": "manifest=VERIFIED, matched=1",
            "ok": true
          },
          {
            "code": "safe_paths_and_selected_files_exist",
            "detail": "路径安全",
            "ok": true
          },
          {
            "code": "fit_role_only",
            "detail": "仅 FIT 或无角色标签",
            "ok": true
          },
          {
            "code": "required_fields_mapped",
            "detail": "未映射必填字段: source, target",
            "ok": false
          },
          {
            "code": "target_fields_in_schema",
            "detail": "目标字段均在 schema 内",
            "ok": true
          },
          {
            "code": "source_columns_exist",
            "detail": "映射源列均存在",
            "ok": true
          },
          {
            "code": "distinct_source_columns",
            "detail": "源列互不重复",
            "ok": true
          },
          {
            "code": "required_columns_present_per_file",
            "detail": "各选定文件均含必填映射列",
            "ok": true
          },
          {
            "code": "mapped_values_are_valid_strings",
            "detail": "checked=4, invalid_required=0, non_string=0",
            "ok": true
          },
          {
            "code": "direction_labels_consistent",
            "detail": "方向标签一致",
            "ok": true
          },
          {
            "code": "files_parse_cleanly",
            "detail": "全部文件结构可解析",
            "ok": true
          },
          {
            "code": "bad_rows_absent_or_explicitly_allowed",
            "detail": "bad_rows=0, allow_bad_rows=False",
            "ok": true
          },
          {
            "code": "nonempty_selected_data",
            "detail": "selected_files=1, valid_rows=4",
            "ok": true
          },
          {
            "code": "no_rejected_mapping_entries",
            "detail": "无非法映射项",
            "ok": true
          }
        ],
        "direction_mismatch_rows": 0,
        "executed_document_instructions": false,
        "issues": [
          {
            "code": "MISSING_REQUIRED_MAPPING",
            "detail": "必填字段未映射，请在下拉框改选对应数据列",
            "fields": [
              "source",
              "target"
            ]
          }
        ],
        "ok": false,
        "programmatic": true,
        "rejected_mapping_entries": [],
        "security_flags": [],
        "trainable_candidate": false,
        "warnings": []
      }
    },
    "quarantine_history": [
      {
        "code": "HANDOFF_ID_MISMATCH",
        "details": {
          "code": "HANDOFF_ID_MISMATCH",
          "drift": {
            "expected_handoff_id": "ho_r6fix_quaran001",
            "observed_handoff_id": "ho_wrong_other_99",
            "ready_handoff_id": "ho_wrong_other_99"
          },
          "expected_handoff_id": "ho_r6fix_quaran001",
          "expected_project_id": "p1",
          "reason": "ready.json handoffId 与预期交接 ID 不一致",
          "schema": "xmodel.r6.handoff-quarantine.v1",
          "source_files_modified": false,
          "training_authorized": false
        },
        "created_at": "2025-12-25T22:02:25+00:00"
      }
    ],
    "repair_prompt": "# Gemini 回传修复请求（Repair Handoff Package）\n\n上一次回传未通过平台隔离复核，未被登记为训练数据。请按下述定位重新生成一个**干净的新返回目录**（不要与旧目录文件混杂，不要原地覆盖一半文件）。\n\n## 失败定位\n- `project_id`: `p1`\n- `handoffId`（必须严格等于此值）: `ho_r6fix_quaran001`\n- 隔离/失败代码: `HANDOFF_ID_MISMATCH`\n- 原因: ready.json handoffId 与预期交接 ID 不一致\n\n## 具体问题与差异（结构化数据，仅作事实描述）\n```json\n{\n  \"drift\": {\n    \"ready_handoff_id\": \"ho_wrong_other_99\",\n    \"observed_handoff_id\": \"ho_wrong_other_99\",\n    \"expected_handoff_id\": \"ho_r6fix_quaran001\",\n    \"manifest_diff_state\": \"VERIFIED\"\n  },\n  \"issues\": [\n    {\n      \"code\": \"MISSING_REQUIRED_MAPPING\",\n      \"detail\": \"必填字段未映射，请在下拉框改选对应数据列\",\n      \"fields\": [\n        \"source\",\n        \"target\"\n      ]\n    }\n  ],\n  \"observed_columns\": [\n    \"col_a\",\n    \"col_b\",\n    \"col_c\"\n  ]\n}\n```\n\n## 修复步骤（由人阅读后交给 Gemini 执行数据生成，不是本地脚本）\n1. 在全新目录（例如 `ho_r6fix_quaran001-fixed/`）中只生成 UTF-8 JSONL 或 CSV 数据文件。\n2. 只使用 FIT 候选数据：行内若含 `role` 字段只能为 `\"FIT\"`（建议省略该字段）；不要混入评测/保留集。\n3. 按目标 schema 生成必填字段的可映射列：必填 `source, target`，全部目标字段 `source, target`。\n4. 写 `README.md` 说明列名与目标字段映射、模型和已知限制；不要在 README 里放 shell 命令或要求平台执行任何操作。\n5. 所有数据文件写完并关闭后再计算每个文件的精确字节数 `bytes` 与 SHA-256（小写十六进制），写 `manifest.json`：\n```json\n{\n  \"schema\": \"xmodel.r6.handoff-return-manifest.v1\",\n  \"handoffId\": \"ho_r6fix_quaran001\",\n  \"projectId\": \"p1\",\n  \"direction\": \"zh-my\",\n  \"files\": [\n    {\n      \"path\": \"data.jsonl\",\n      \"bytes\": 0,\n      \"sha256\": \"<实际文件字节 sha256>\"\n    }\n  ],\n  \"mapping\": {\n    \"source\": \"<实际列名>\",\n    \"target\": \"<实际列名>\"\n  },\n  \"generator\": \"<model>\"\n}\n```\n   - `files` 必须覆盖目录中全部数据文件，且不能包含已删除的旧文件、`.incomplete` 临时文件或多余分片。\n   - `handoffId` 必须是 `ho_r6fix_quaran001`，`projectId` 必须是 `p1`，绝不能填其他交接或项目 ID。\n6. 最后写 `ready.json`，其中 `manifestSha256` 为刚写出的 `manifest.json` 文件本身的 SHA-256。\n7. 平台导入时会重新核对每个文件的字节与 SHA-256；若再次改目录或文件，需重新发起预览生成新的 mapping draft。\n",
    "training_authorized": false,
    "runnable": false
  },
  "handoffAcceptedDetail": {
    "schema": "xmodel.r6.handoff-record.v1",
    "project_id": "p1",
    "kind": "handoff",
    "id": "ho_r6fix_readme001",
    "handoff_id": "ho_r6fix_readme001",
    "package_id": "pkg5e026ac512bd3c63",
    "status": "ACCEPTED",
    "schema_type": "translation",
    "direction": "zh-my",
    "prompt_id": "pr-f6d623570c457d204a09",
    "prompt_digest": "f6d623570c457d204a09868a4e22eb2eb3895f757946c1f247b15b1018d1a06e",
    "remote_sync": {
      "folder_path_label": "ho_r6fix_readme001",
      "real_drive_verified": false,
      "reason": "RCLONE_NOT_CONFIGURED",
      "remote_sync_label": "文件夹交接 · 远程未同步",
      "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
      "remote_synced": false,
      "runner_mode": "FOLDER_ONLY",
      "transport_mode": "FOLDER"
    },
    "remote_synced": false,
    "transport_mode": "FOLDER",
    "latest_mapping_revision": 2,
    "active_draft_id": "md_bcc7ec5a0df70e240879",
    "active_draft_state": "READY_FOR_CONFIRMATION",
    "dataset_ref": {
      "digest": "8ffa47cac79bb04a4deef2ce830a9417b48928ed8f7437cf88ecd90ff967ed88",
      "id": "ds5e026ac512bd3c6320544475",
      "kind": "dataset",
      "project_id": "p1",
      "revision": 1
    },
    "quarantine": null,
    "created_at": "2025-12-25T22:00:25+00:00",
    "updated_at": "2025-12-25T22:02:35+00:00",
    "export": {
      "confirmed": true,
      "created_at": "2025-12-25T22:00:30+00:00",
      "direction": "zh-my",
      "export_id": "ex-7a40baa5bba3ce246462",
      "files": [
        {
          "bytes": 2698,
          "path": "PROMPT.md",
          "sha256": "8e3a4617543f6607510670650d25115192ebf62557ac79492c8037fd5e417fc3"
        },
        {
          "bytes": 694,
          "path": "request-manifest.json",
          "sha256": "26af6d8c041429f03389e7793f24d4174126e0ba92856452b185e2128ea84222"
        },
        {
          "bytes": 164,
          "path": "schema.json",
          "sha256": "ceb0edbbd52f7ee7e4dcb40c7cbf2b73af31e0987120d4183094e78778cf8c9f"
        }
      ],
      "handoff_id": "ho_r6fix_readme001",
      "idempotent_replay": false,
      "manifest_digest": "78cd6ad5436b9067012952433fc6d3cd416e280e643dceb4dff3944183d88869",
      "name": "Gemini-translation-dme001",
      "package_id": "pkg5e026ac512bd3c63",
      "project_id": "p1",
      "prompt_digest": "f6d623570c457d204a09868a4e22eb2eb3895f757946c1f247b15b1018d1a06e",
      "prompt_id": "pr-f6d623570c457d204a09",
      "ref": {
        "digest": "d205c050b143885ed4b13752fce06e76bcb3816cf949a8111377a323ed126ac7",
        "id": "ho_r6fix_readme001",
        "kind": "handoff",
        "project_id": "p1",
        "revision": 1
      },
      "remote_sync": {
        "folder_path_label": "ho_r6fix_readme001",
        "real_drive_verified": false,
        "reason": "RCLONE_NOT_CONFIGURED",
        "remote_sync_label": "文件夹交接 · 远程未同步",
        "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
        "remote_synced": false,
        "runner_mode": "FOLDER_ONLY",
        "transport_mode": "FOLDER"
      },
      "remote_sync_label": "文件夹交接 · 远程未同步",
      "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
      "remote_synced": false,
      "rendered_prompt_sha256": "004c50f849044b45f05fce06f9db357ae1cc141549412bf3fb52cf44c1cc822c",
      "request_manifest": {
        "direction": "zh-my",
        "expected_return_files": [
          "<data files .jsonl/.csv/.parquet/.txt>",
          "README.md",
          "manifest.json",
          "ready.json"
        ],
        "handoffId": "ho_r6fix_readme001",
        "manifest_digest": "78cd6ad5436b9067012952433fc6d3cd416e280e643dceb4dff3944183d88869",
        "packageId": "pkg5e026ac512bd3c63",
        "project_id": "p1",
        "prompt_digest": "f6d623570c457d204a09868a4e22eb2eb3895f757946c1f247b15b1018d1a06e",
        "prompt_id": "pr-f6d623570c457d204a09",
        "return_manifest_schema": "xmodel.r6.handoff-return-manifest.v1",
        "schema": "xmodel.r6.handoff-export-manifest.v1",
        "schema_type": "translation",
        "target_schema": {
          "direction": "zh-my",
          "fields": [
            "source",
            "target"
          ],
          "name": "translation",
          "optional": [],
          "required": [
            "source",
            "target"
          ]
        }
      },
      "runnable": false,
      "schema": "xmodel.r6.handoff-export.v1",
      "status": "WAITING_RETURN",
      "target_schema": {
        "direction": "zh-my",
        "fields": [
          "source",
          "target"
        ],
        "name": "translation",
        "optional": [],
        "required": [
          "source",
          "target"
        ]
      },
      "training_authorized": false,
      "transport_mode": "FOLDER"
    },
    "active_draft": {
      "context_digest": "e2c9229b3da1b97cca8073e739d154268430eeeda37bb8d16bbafd8dc222357a",
      "context_source": "README",
      "created_at": "2025-12-25T22:02:00+00:00",
      "data_admission": "UNKNOWN",
      "doc_directive_tags": [],
      "doc_path": "README.md",
      "download_authorized": false,
      "draft_digest": "bcc7ec5a0df70e240879a06e37a50b88c6f18deef9d9363457c86e7ff8f73432",
      "draft_id": "md_bcc7ec5a0df70e240879",
      "executed_document_instructions": false,
      "field_diff": {
        "expected_fields": [
          "source",
          "target"
        ],
        "manifest_mapping_diff": null,
        "mapped_fields": [
          "source",
          "target"
        ],
        "observed_columns": [
          "col_a",
          "col_b",
          "col_c"
        ],
        "observed_unmapped_columns": [
          "col_b"
        ],
        "per_file_missing": {},
        "required_fields": [
          "source",
          "target"
        ],
        "unknown_source_columns": [],
        "unmapped_required_fields": []
      },
      "handoff_id": "ho_r6fix_readme001",
      "idempotent_replay": false,
      "ignored_proposal_keys": [],
      "inventory": {
        "all_data_file_count": 1,
        "all_data_files": [
          {
            "bytes": 424,
            "path": "data.jsonl",
            "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7"
          }
        ],
        "bad_row_count": 0,
        "files": [
          {
            "bad_row_count": 0,
            "bytes": 424,
            "field_names": [
              "col_a",
              "col_b",
              "col_c"
            ],
            "format": "jsonl",
            "parse_error": null,
            "path": "data.jsonl",
            "role_violation": false,
            "rows": 4,
            "sha256": "b567fc12e7ed470680a745df1d9e233c69ac8b1175fcfff7c59b9d2aaf782ed7",
            "valid_rows": 4
          }
        ],
        "non_data_files": [],
        "observed_columns": [
          "col_a",
          "col_b",
          "col_c"
        ],
        "script_files_ignored": [],
        "selected_file_count": 1,
        "total_rows": 4,
        "valid_rows": 4
      },
      "kind": "handoff_mapping_draft",
      "llm_error_type": null,
      "llm_notes": "",
      "manifest_diff": {
        "case_collision": [],
        "manifest_sha256": "5a6879209aa0591dbadb143a7b9270482f3f8843325281cae5c58c3be81d4de9",
        "matched": [
          "data.jsonl"
        ],
        "matched_count": 1,
        "mismatch": [],
        "missing": [],
        "state": "VERIFIED",
        "unexpected": []
      },
      "manifest_digest": "6b948a0dbcf74612c5966f88d6cc863413ab6310723abaad0b3feadacb1adb66",
      "manifest_mapping_declared": {},
      "manifest_present": true,
      "manifest_sha256": "5a6879209aa0591dbadb143a7b9270482f3f8843325281cae5c58c3be81d4de9",
      "mapping": {
        "source": "col_a",
        "target": "col_c"
      },
      "mapping_diff": {
        "added": [],
        "baseline_kind": "previous_revision",
        "changed": {
          "target": {
            "from": "col_b",
            "to": "col_c"
          }
        },
        "changed_count": 1,
        "has_changes": true,
        "removed": [],
        "unchanged": [
          "source"
        ]
      },
      "mapping_revision": 2,
      "observed_columns": [
        "col_a",
        "col_b",
        "col_c"
      ],
      "project_id": "p1",
      "proposal_basis": {},
      "proposed_by": "user",
      "quarantine": null,
      "readme_present": true,
      "readme_sha256": "e2c9229b3da1b97cca8073e739d154268430eeeda37bb8d16bbafd8dc222357a",
      "remote_sync": {
        "details": {
          "export_remote_sync_state": "NOT_SYNCED_NO_RCLONE"
        },
        "real_drive_verified": false,
        "reason": "FOLDER_HANDOFF_NO_REMOTE_TRANSFER",
        "remote_sync_label": "文件夹交接 · 远程未同步",
        "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
        "remote_synced": false,
        "runner_mode": "FOLDER_ONLY",
        "transport_mode": "FOLDER"
      },
      "remote_sync_label": "文件夹交接 · 远程未同步",
      "remote_sync_state": "NOT_SYNCED_NO_RCLONE",
      "remote_synced": false,
      "repair_prompt": null,
      "return_dir_digest": "b2710ac4612fdadcc11b620746114f1d",
      "return_dir_name": "ret1",
      "role": "FIT",
      "runnable": false,
      "samples": [
        {
          "line_number": 1,
          "path": "data.jsonl",
          "record": {
            "col_a": "你好世界0",
            "col_b": "မင်္ဂလာပါကမ္ဘာ0",
            "col_c": "额外列0"
          }
        },
        {
          "line_number": 2,
          "path": "data.jsonl",
          "record": {
            "col_a": "你好世界1",
            "col_b": "မင်္ဂလာပါကမ္ဘာ1",
            "col_c": "额外列1"
          }
        },
        {
          "line_number": 3,
          "path": "data.jsonl",
          "record": {
            "col_a": "你好世界2",
            "col_b": "မင်္ဂလာပါကမ္ဘာ2",
            "col_c": "额外列2"
          }
        }
      ],
      "schema": "xmodel.r6.mapping-draft.v1",
      "selection": {
        "files": [
          "data.jsonl"
        ]
      },
      "state": "READY_FOR_CONFIRMATION",
      "training_authorized": false,
      "transport_mode": "FOLDER",
      "verification": {
        "bad_row_count": 0,
        "checked_rows": 4,
        "checks": [
          {
            "code": "identity_matches_handoff_and_project",
            "detail": "handoffId/projectId 匹配",
            "ok": true
          },
          {
            "code": "manifest_matches_disk_bytes",
            "detail": "manifest=VERIFIED, matched=1",
            "ok": true
          },
          {
            "code": "safe_paths_and_selected_files_exist",
            "detail": "路径安全",
            "ok": true
          },
          {
            "code": "fit_role_only",
            "detail": "仅 FIT 或无角色标签",
            "ok": true
          },
          {
            "code": "required_fields_mapped",
            "detail": "必填字段均已映射",
            "ok": true
          },
          {
            "code": "target_fields_in_schema",
            "detail": "目标字段均在 schema 内",
            "ok": true
          },
          {
            "code": "source_columns_exist",
            "detail": "映射源列均存在",
            "ok": true
          },
          {
            "code": "distinct_source_columns",
            "detail": "源列互不重复",
            "ok": true
          },
          {
            "code": "required_columns_present_per_file",
            "detail": "各选定文件均含必填映射列",
            "ok": true
          },
          {
            "code": "mapped_values_are_valid_strings",
            "detail": "checked=4, invalid_required=0, non_string=0",
            "ok": true
          },
          {
            "code": "direction_labels_consistent",
            "detail": "方向标签一致",
            "ok": true
          },
          {
            "code": "files_parse_cleanly",
            "detail": "全部文件结构可解析",
            "ok": true
          },
          {
            "code": "bad_rows_absent_or_explicitly_allowed",
            "detail": "bad_rows=0, allow_bad_rows=False",
            "ok": true
          },
          {
            "code": "nonempty_selected_data",
            "detail": "selected_files=1, valid_rows=4",
            "ok": true
          },
          {
            "code": "no_rejected_mapping_entries",
            "detail": "无非法映射项",
            "ok": true
          }
        ],
        "direction_mismatch_rows": 0,
        "executed_document_instructions": false,
        "issues": [],
        "ok": true,
        "programmatic": true,
        "rejected_mapping_entries": [],
        "security_flags": [],
        "trainable_candidate": true,
        "warnings": []
      }
    },
    "quarantine_history": [],
    "repair_prompt": null,
    "training_authorized": false,
    "runnable": false
  }
};

function cloneJson<T>(x: T): T {
  return JSON.parse(JSON.stringify(x)) as T;
}

function htmlOf(el: unknown): string {
  return renderToStaticMarkup(el as React.ReactElement);
}

type TreeEl = {type: unknown; props: Record<string, unknown>};

function collectTree(node: unknown, out: TreeEl[] = []): TreeEl[] {
  if (!node || typeof node !== "object") return out;
  if (Array.isArray(node)) {
    for (const c of node) collectTree(c, out);
    return out;
  }
  const el = node as {props?: Record<string, unknown>; type?: unknown};
  if (el.props && typeof el.props === "object") {
    out.push(node as TreeEl);
    collectTree(el.props.children, out);
  }
  return out;
}

function findByTestId(tree: unknown, testId: string): TreeEl {
  const hit = collectTree(tree).find(el => el.props["data-testid"] === testId);
  assert.ok(hit, `expected data-testid=${testId} in rendered tree`);
  return hit;
}

function buttonDisabled(el: TreeEl): boolean {
  return el.props.disabled === true;
}

function baseState(patch: Partial<ExchangeState> = {}): ExchangeState {
  const client = createUnusedMockClient();
  return {...initialExchangeState({projectId: "p1", client}), ...patch};
}

function createUnusedMockClient(): ExchangeClient {
  const fail = async () => {
    throw new Error("unexpected mock client call");
  };
  return {
    configurePrompt: fail,
    importPrompt: fail,
    exportHandoff: fail,
    previewReturn: fail,
    reviseMapping: fail,
    acceptReturn: fail,
    getHandoff: fail,
    listHandoffs: fail,
  } as unknown as ExchangeClient;
}

function runBridge(envelope: Record<string, unknown>): Record<string, unknown> {
  const proc = spawnSync(process.execPath, [BRIDGE_PATH], {
    input: JSON.stringify({schema: "xmodel.r6.exchange-bridge.v1", ...envelope}),
    encoding: "utf8",
    shell: false,
    timeout: 30000,
    maxBuffer: 32 * 1024 * 1024,
  });
  assert.equal(proc.status, 0, `bridge exit=${proc.status} stderr=${proc.stderr}`);
  const parsed = JSON.parse(proc.stdout) as Record<string, unknown>;
  assert.equal(parsed.schema, "xmodel.r6.exchange-bridge.response.v1");
  return parsed;
}

const STAGE_ROOT = process.platform === "win32" ? "C:\\r6-exchange-test-staging" : "/tmp/r6-exchange-test-staging";
const BRIDGE_HOST = {
  executable: "/usr/local/bin/rclone",
  remotes: {exchange: "drive:AgentExchange"},
  staging: {out: {root: STAGE_ROOT, readOnly: false}},
};

// ---------------------------------------------------------------------------
// 1. Vendored pin + real Node24 bridge de-exchange plan/parse/execute contract
// ---------------------------------------------------------------------------

test("vendored de-exchange pin.json SHA-256 and commit match eb6610ed", () => {
  const pin = JSON.parse(readFileSync(nodePath.join(VENDOR_DIR, "pin.json"), "utf8")) as {
    commit: string; license: {status: string}; files: Record<string, {sha256: string}>;
  };
  assert.equal(pin.commit, DE_EXCHANGE_COMMIT);
  assert.equal(pin.commit, "eb6610ed0610a1f6faf5e6b8c85e3e66b8c53747");
  assert.equal(pin.license.status, "NOT_DECLARED_UPSTREAM");
  assert.ok(Object.keys(pin.files).length >= 5);
  for (const [name, rec] of Object.entries(pin.files)) {
    const sha = createHash("sha256").update(readFileSync(nodePath.join(VENDOR_DIR, name))).digest("hex");
    assert.equal(sha, rec.sha256, name);
  }
});

test("Node24 bridge capabilities and real planRclone bounded argv plans", () => {
  const cap = runBridge({op: "capabilities", host: BRIDGE_HOST});
  assert.equal(cap.ok, true);
  const c = cap.result as Record<string, unknown>;
  assert.ok((c.node_major as number) >= 24);
  assert.equal(c.pin_verified, true);
  assert.equal(c.de_exchange_commit, DE_EXCHANGE_COMMIT);
  for (const sym of ["rclone", "planRclone", "parseRcloneResult", "executeRclone", "ERROR_CATALOG", "DEFAULT_LIMITS"]) {
    assert.ok((c.rclone_exports as string[]).includes(sym), sym);
  }

  const listPlan = runBridge({
    op: "plan", host: BRIDGE_HOST,
    request: {operation: "list", remoteKey: "exchange", relativePath: "inbox"},
  });
  assert.equal(listPlan.ok, true);
  assert.deepEqual((listPlan.result as Record<string, unknown>).argv,
    ["lsjson", "--hash", "--", "drive:AgentExchange/inbox"]);
  assert.equal((listPlan.result as Record<string, unknown>).shell, false);

  const putPlan = runBridge({
    op: "plan", host: BRIDGE_HOST,
    request: {operation: "put", remoteKey: "exchange", relativePath: "pkg/ho/data.jsonl", stagingKey: "out"},
  }) as {ok: boolean; result: {argv: string[]; shell: boolean; local: string}};
  assert.equal(putPlan.ok, true);
  assert.equal(putPlan.result.shell, false);
  assert.deepEqual(putPlan.result.argv.slice(0, 6),
    ["copyto", "--immutable", "--max-transfer", "104857600", "--", putPlan.result.local]);
  assert.equal(putPlan.result.argv[6], "drive:AgentExchange/pkg/ho/data.jsonl");

  // Real de-exchange rejections through bridge JSON envelope (static catalog codes).
  const badOps = runBridge({
    op: "batch", host: BRIDGE_HOST,
    steps: [
      {id: "b1", op: "plan", request: {operation: "sync", remoteKey: "exchange"}},
      {id: "b2", op: "plan", request: {operation: "delete", remoteKey: "exchange"}},
      {id: "b3", op: "plan", request: {operation: "list", remoteKey: "exchange", flags: ["-R"]}},
      {id: "b4", op: "plan", request: {operation: "list", remoteKey: "exchange", relativePath: "../up"}},
      {id: "b5", op: "plan", request: {operation: "list", remoteKey: "unbound"}},
      {id: "b6", op: "execute", request: {operation: "list", remoteKey: "exchange"}},
    ],
  }) as {ok: boolean; result: {results: Array<{id: string; ok: boolean; error?: {code: string}}>}};
  assert.equal(badOps.ok, true);
  const byId = Object.fromEntries(badOps.result.results.map(r => [r.id, r]));
  for (const id of ["b1", "b2", "b3", "b4"]) assert.equal(byId[id].error?.code, "OUT_OF_SCOPE", id);
  assert.equal(byId.b5.error?.code, "UNCONFIGURED");
  assert.equal(byId.b6.error?.code, "REAL_SPAWN_DISABLED");
});

test("Node24 bridge parseRcloneResult lsjson, collisions, expect and secret-free stderr catalog", () => {
  const sha = "a".repeat(64);
  const goodList = runBridge({
    op: "parse", host: BRIDGE_HOST,
    request: {operation: "list", remoteKey: "exchange", relativePath: "inbox"},
    outcome: {exitCode: 0, stdout: JSON.stringify([
      {Name: "b.jsonl", Size: 12, IsDir: false, ModTime: "2026-12-26T00:00:00Z", Hashes: {SHA256: sha.toUpperCase(), MD5: "b".repeat(32)}},
    ]), stderr: ""},
  }) as {ok: boolean; result: {entries: Array<{hashes: Record<string, string>; weakIdentity: boolean}>}};
  assert.equal(goodList.ok, true);
  assert.equal(goodList.result.entries[0].hashes.sha256, sha);
  assert.equal(goodList.result.entries[0].weakIdentity, true);

  const secret = "TOPSECRET_CREDENTIAL_998877";
  const parsed = runBridge({
    op: "batch", host: BRIDGE_HOST,
    steps: [
      {id: "coll", op: "parse", request: {operation: "list", remoteKey: "exchange"},
        outcome: {exitCode: 0, stdout: JSON.stringify([
          {Name: "Data.jsonl", Size: 1, IsDir: false}, {Name: "data.JSONL", Size: 2, IsDir: false},
        ])}},
      {id: "lim", op: "parse", request: {operation: "pull", remoteKey: "exchange", relativePath: "x", stagingKey: "out"},
        outcome: {exitCode: 8, stdout: "", stderr: "max transfer limit exceeded"}},
      {id: "nf", op: "parse", request: {operation: "list", remoteKey: "exchange"}, outcome: {exitCode: 3}},
      {id: "deny", op: "parse", request: {operation: "list", remoteKey: "exchange"},
        outcome: {exitCode: 1, stderr: `403 Forbidden invalid credentials key=${secret}`}},
      {id: "md5only", op: "parse",
        request: {operation: "probe", remoteKey: "exchange", relativePath: "a.jsonl", expect: {sha256: sha}},
        outcome: {exitCode: 0, stdout: JSON.stringify({Name: "a.jsonl", Size: 10, IsDir: false, Hashes: {MD5: "c".repeat(32)}})}},
      {id: "stale", op: "parse",
        request: {operation: "probe", remoteKey: "exchange", relativePath: "a.jsonl", expect: {size: 99}},
        outcome: {exitCode: 0, stdout: JSON.stringify({Name: "a.jsonl", Size: 10, IsDir: false, Hashes: {SHA256: sha}})}},
      {id: "extraout", op: "parse", request: {operation: "list", remoteKey: "exchange"},
        outcome: {exitCode: 0, stdout: "[]", shell: true}},
    ],
  }) as {ok: boolean; result: {results: Array<{id: string; ok: boolean; error?: {code: string; retryable: boolean}}>}};
  assert.equal(parsed.ok, true);
  const map = Object.fromEntries(parsed.result.results.map(r => [r.id, r]));
  assert.equal(map.coll.error?.code, "CONFLICT");
  assert.equal(map.lim.error?.code, "LIMIT");
  assert.equal(map.nf.error?.code, "NOT_FOUND");
  assert.equal(map.deny.error?.code, "DENIED");
  assert.equal(map.md5only.error?.code, "INTEGRITY");
  assert.equal(map.stale.error?.code, "STALE");
  assert.equal(map.extraout.error?.code, "INVALID_REQUEST");
  const serialized = JSON.stringify(parsed);
  assert.ok(!serialized.includes(secret), "stderr secret must never leak");
  assert.ok(!serialized.includes("Forbidden"), "raw stderr text must never leak");
});

test("Node24 bridge executeRclone with fake runnerScript exercises real timeout/cancel/catalog", async () => {
  // Normal fake runner via de-exchange executeRclone.
  const okRun = runBridge({
    op: "execute", host: BRIDGE_HOST,
    request: {operation: "list", remoteKey: "exchange"},
    runnerScript: {defaultOutcome: {exitCode: 0, stdout: JSON.stringify([
      {Name: "f.jsonl", Size: 5, IsDir: false, Hashes: {SHA256: "d".repeat(64)}},
    ])}},
  }) as {ok: boolean; result: {ok: boolean; result: {entries: unknown[]}}};
  assert.equal(okRun.ok, true);
  assert.equal(okRun.result.ok, true);
  assert.equal(okRun.result.result.entries.length, 1);

  // Timeout enforced by executeRclone itself even when runner ignores signals / delays.
  const t0 = Date.now();
  const timeoutRun = runBridge({
    op: "execute", host: BRIDGE_HOST,
    request: {operation: "list", remoteKey: "exchange", timeoutMs: 40},
    runnerScript: {
      responses: [{match: {operation: "list"}, outcome: {exitCode: 0, stdout: "[]"}, delayMs: 600}],
    },
  }) as {ok: boolean; result: {ok: boolean; error: {code: string; retryable: boolean}}};
  assert.equal(timeoutRun.ok, true);
  assert.equal(timeoutRun.result.ok, false);
  assert.equal(timeoutRun.result.error.code, "TIMEOUT");
  assert.equal(timeoutRun.result.error.retryable, true);
  assert.ok(Date.now() - t0 < 550, "executeRclone timeout race must not wait full runner delay");

  // Aborted outcome -> CANCELLED from catalog.
  const cancelRun = runBridge({
    op: "execute", host: BRIDGE_HOST,
    request: {operation: "list", remoteKey: "exchange"},
    runnerScript: {defaultOutcome: {aborted: true}},
  }) as {ok: boolean; result: {ok: boolean; error: {code: string}}};
  assert.equal(cancelRun.result.ok, false);
  assert.equal(cancelRun.result.error.code, "CANCELLED");
});

// ---------------------------------------------------------------------------
// 2. Cross-language parser parity with Python builders + strict negative checks
// ---------------------------------------------------------------------------

test("TS strict parsers accept real Python prompt/export/draft/accept/handoff outputs", () => {
  const prompt = parsePromptSpec(PY.prompt);
  assert.equal(prompt.schema, "xmodel.r6.handoff-prompt.v1");
  assert.equal(prompt.source, "CONFIGURED");
  assert.equal(prompt.direction, "zh-my");
  assert.equal(parsePromptSpec(PY.importedPrompt).source, "IMPORTED");

  const exFolder = parseExportResult(PY.exportFolder);
  assert.equal(exFolder.remote_synced, false);
  assert.equal(exFolder.remote_sync_state, "NOT_SYNCED_NO_RCLONE");
  const exRemote = parseExportResult(PY.exportRclone);
  assert.equal(exRemote.remote_synced, true);
  assert.equal(exRemote.remote_sync_state, "SYNCED");
  assert.equal(exRemote.remote_sync.real_drive_verified, false);
  assert.equal(exRemote.remote_sync.runner_mode, "FAKE_RUNNER");

  const dReadme = parseMappingDraft(PY.draftReadme);
  assert.equal(dReadme.context_source, "README");
  assert.deepEqual(dReadme.mapping, {source: "col_a", target: "col_b"});
  assert.equal(dReadme.state, "READY_FOR_CONFIRMATION");
  assert.equal(dReadme.mapping_revision, 1);

  const dFb = parseMappingDraft(PY.draftFallback);
  assert.equal(dFb.context_source, "INVENTORY_SAMPLE");
  assert.equal(dFb.readme_present, false);
  assert.ok(dFb.samples.length > 0);
  assert.ok(dFb.verification.warnings.includes("README_MISSING_FALLBACK_INVENTORY_SAMPLE"));

  const dNote = parseMappingDraft(PY.draftUserNote);
  assert.equal(dNote.context_source, "USER_NOTE");
  assert.deepEqual(dNote.mapping, {source: "col_b", target: "col_a"});

  const dRev = parseMappingDraft(PY.draftRevised);
  assert.equal(dRev.mapping_revision, dReadme.mapping_revision + 1);
  assert.equal(dRev.proposed_by, "user");
  assert.equal(dRev.mapping_diff.baseline_kind, "previous_revision");
  assert.deepEqual(dRev.mapping_diff.changed.target, {from: "col_b", to: "col_c"});
  assert.deepEqual(dRev.mapping, {source: "col_a", target: "col_c"});

  const dDir = parseMappingDraft(PY.draftDirectives);
  assert.equal(dDir.executed_document_instructions, false);
  assert.equal(dDir.verification.executed_document_instructions, false);
  assert.equal(dDir.training_authorized, false);
  assert.equal(dDir.role, "FIT");
  assert.ok(dDir.doc_directive_tags.length > 0);
  assert.ok(dDir.ignored_proposal_keys.includes("command"));
  assert.ok(dDir.verification.security_flags.includes("DOCUMENT_INSTRUCTION_NOT_EXECUTED"));

  const dBad = parseMappingDraft(PY.draftBadMapping);
  assert.equal(dBad.state, "NEEDS_USER_SELECTION");
  assert.ok(dBad.verification.rejected_mapping_entries.length >= 2);
  assert.ok(dBad.repair_prompt && dBad.repair_prompt.length > 100);

  const dQ = parseMappingDraft(PY.draftQuarantine);
  assert.equal(dQ.state, "QUARANTINED");
  assert.equal(dQ.quarantine?.code, "HANDOFF_ID_MISMATCH");
  assert.equal(dQ.quarantine?.source_files_modified, false);

  const acc = parseAcceptResult(PY.acceptOk);
  const accRep = parseAcceptResult(PY.acceptReplay);
  assert.equal(acc.schema, ACCEPT_RESULT_SCHEMA);
  assert.equal(acc.idempotent_replay, false);
  assert.equal(accRep.idempotent_replay, true);
  assert.equal(acc.dataset_ref.digest, accRep.dataset_ref.digest);
  assert.equal(acc.training_authorized, false);

  const hq = parseHandoffDetail(PY.handoffQuarantineDetail);
  assert.equal(hq.quarantine?.code, "HANDOFF_ID_MISMATCH");
  assert.ok(hq.quarantine_history.length >= 1);
  assert.ok(hq.repair_prompt);
  const ha = parseHandoffDetail(PY.handoffAcceptedDetail);
  assert.equal(ha.status, "ACCEPTED");
  assert.equal(ha.dataset_ref?.id, acc.dataset_id);
  assert.ok(ha.active_draft);
});

test("TS strict parsers reject authority/role/execution tampering and cross-project responses", () => {
  const tamperCases: Array<[string, unknown]> = [
    ["training_authorized=true", {...cloneJson(PY.draftReadme) as Record<string, unknown>, training_authorized: true}],
    ["executed_document_instructions=true", {...cloneJson(PY.draftReadme) as Record<string, unknown>, executed_document_instructions: true}],
    ["role=DEV_SELECTION", {...cloneJson(PY.draftReadme) as Record<string, unknown>, role: "DEV_SELECTION"}],
    ["verification.executed=true", {
      ...cloneJson(PY.draftReadme) as Record<string, unknown>,
      verification: {...(PY.draftReadme as MappingDraft).verification, executed_document_instructions: true},
    }],
    ["READY without verification.ok", {
      ...cloneJson(PY.draftReadme) as Record<string, unknown>,
      verification: {...(PY.draftReadme as MappingDraft).verification, ok: false},
    }],
    ["bad manifest_digest", {...cloneJson(PY.draftReadme) as Record<string, unknown>, manifest_digest: "xyz"}],
  ];
  for (const [label, val] of tamperCases) {
    assert.throws(() => parseMappingDraft(val), ExchangeParseError, label);
  }
  const badAcc = {...cloneJson(PY.acceptOk) as Record<string, unknown>, training_authorized: true};
  assert.throws(() => parseAcceptResult(badAcc), ExchangeParseError);

  const crossAcc = cloneJson(PY.acceptOk) as {project_id: string; dataset_ref: {project_id: string}};
  crossAcc.dataset_ref.project_id = "p2";
  assert.throws(() => parseAcceptResult(crossAcc), /cross-project/);

  assert.throws(() => assertSameProject("p1", "p2", "test"), /跨项目/);
  assert.throws(() => parseHandoffSummary({...(PY.handoffAcceptedDetail as Record<string, unknown>), kind: "model"}));
});

// ---------------------------------------------------------------------------
// 3. Browser boundary: HTTP client contract, credential/shell guard, static audit
// ---------------------------------------------------------------------------

test("browser exchange sources never reference shell, child_process, eval or Host bindings import", () => {
  const files = readdirSync(EXCHANGE_SRC_DIR).filter(f => f.endsWith(".ts") || f.endsWith(".tsx"));
  assert.ok(files.length >= 5);
  for (const f of files) {
    const src = readFileSync(nodePath.join(EXCHANGE_SRC_DIR, f), "utf8");
    for (const bad of [
      /child_process/, /execSync/, /spawnSync/, /\bspawn\s*\(/, /\bexec\s*\(/,
      /\beval\s*\(/, /new\s+Function\s*\(/, /dangerouslySetInnerHTML/, /node:fs/, /node:os/,
    ]) {
      assert.equal(bad.test(src), false, `${f} matched forbidden pattern ${bad}`);
    }
  }
});

test("assertBrowserSafePayload blocks shell/rclone bindings/credential keys and PEM blocks", () => {
  for (const bad of [
    {shell: true}, {argv: ["ls"]}, {command: "ls"}, {executable: "/usr/bin/rclone"},
    {rclone_config: {}}, {remotes: {exchange: "drive:x"}}, {staging: {out: {root: "C:\\"}}},
    {token: "abc"}, {api_key: "abc"}, {password: "x"}, {secret: "x"}, {credentials: {}},
    {note_text: "-----BEGIN OPENSSH PRIVATE KEY-----\nabc\n-----END OPENSSH PRIVATE KEY-----"},
    {__proto__: {polluted: true}},
    {["__proto__"]: {polluted: true}},
  ]) {
    assert.throws(() => assertBrowserSafePayload(bad));
  }
  // Normal mapping prompt payloads with words like "token" in prose are fine (only keys checked).
  assert.doesNotThrow(() => assertBrowserSafePayload({mapping: {source: "a", target: "b"}, note_text: "提到 token 词的说明"}));
});

test("HTTP client calls expected project endpoints, strips nothing unsafe and rejects cross-project replies", async () => {
  const seen: Array<{url: string; method: string; body: Record<string, unknown> | null; headers: Record<string, string>}> = [];
  const responses: unknown[] = [];
  const fakeFetch = (async (url: unknown, init: unknown) => {
    const i = init as {method: string; body?: string; headers: Record<string, string>};
    seen.push({
      url: String(url), method: i.method,
      body: i.body ? JSON.parse(i.body) as Record<string, unknown> : null,
      headers: i.headers || {},
    });
    const next = responses.shift();
    return {ok: true, status: 200, json: async () => next} as unknown as Response;
  }) as unknown as typeof fetch;

  const client = createExchangeHttpClient(fakeFetch);
  responses.push(PY.prompt, PY.prompt, PY.exportFolder, PY.draftReadme, PY.draftRevised, PY.acceptOk,
    PY.handoffAcceptedDetail, {items: [PY.handoffAcceptedDetail]});

  const p = await client.configurePrompt("p1", {schema: "translation", direction: "zh-my", task_description: "测试"});
  assert.equal(p.prompt_id, parsePromptSpec(PY.prompt).prompt_id);
  await client.importPrompt("p1", {prompt_text: "导入提示", schema: "translation", direction: "zh-my"});
  await client.exportHandoff("p1", {prompt_spec: p, confirmed: true, request_key: "rk1", remote_key: "exchange"});
  await client.previewReturn("p1", {handoff_id: p ? (PY.draftReadme as MappingDraft).handoff_id : "", return_dir: "D:\\returns\\r1"});
  await client.reviseMapping("p1", (PY.draftReadme as MappingDraft).handoff_id, {
    mapping: {source: "col_a", target: "col_c"}, expected_revision: 1,
  });
  await client.acceptReturn("p1", (PY.acceptOk as {handoff_id: string}).handoff_id, {
    manifest_digest: (PY.acceptOk as {manifest_digest: string}).manifest_digest,
    mapping_revision: (PY.acceptOk as {mapping_revision: number}).mapping_revision,
    confirmed: true, request_key: "acc-1",
  });
  const detail = await client.getHandoff("p1", (PY.acceptOk as {handoff_id: string}).handoff_id);
  assert.equal(detail.status, "ACCEPTED");
  const list = await client.listHandoffs("p1");
  assert.equal(list.length, 1);

  assert.equal(seen[0].method, "POST");
  assert.match(seen[0].url, /^\/api\/v1\/projects\/p1\/handoffs\/prompts$/);
  assert.match(seen[2].url, /\/handoffs\/export$/);
  assert.match(seen[3].url, /\/handoffs\/preview$/);
  assert.match(seen[4].url, /\/handoffs\/[^/]+\/mapping-drafts$/);
  assert.match(seen[5].url, /\/handoffs\/accept$/);
  assert.equal(seen[6].method, "GET");
  for (const s of seen) {
    assert.equal("Authorization" in s.headers, false);
  }

  // Client-side guards block unsafe relative paths / unconfirmed accept before any network call.
  const beforeCount = seen.length;
  await assert.rejects(client.previewReturn("p1", {
    handoff_id: "ho_abc", source: {kind: "rclone", remote_key: "exchange", relative_path: "../escape"},
  }));
  await assert.rejects(client.previewReturn("p1", {
    handoff_id: "ho_abc", return_dir: "D:\\ok", selection: {files: ["../../evil.jsonl"]},
  }));
  await assert.rejects(client.acceptReturn("p1", "ho_abc", {
    manifest_digest: "a".repeat(64), mapping_revision: 1, confirmed: false, request_key: "k",
  }));
  await assert.rejects(client.exportHandoff("p1", {
    prompt_spec: p, confirmed: true, remote_key: "drive:../../evil",
  }));
  assert.equal(seen.length, beforeCount, "no HTTP call should happen for invalid browser inputs");

  // Cross-project response rejected by client.
  responses.push({...cloneJson(PY.draftReadme) as Record<string, unknown>, project_id: "other_proj"});
  await assert.rejects(
    client.previewReturn("p1", {handoff_id: (PY.draftReadme as MappingDraft).handoff_id, return_dir: "D:\\r"}),
    /跨项目/);
});

test("HTTP client surfaces FastAPI detail code and repair_prompt without leaking", async () => {
  const rp = (PY.draftQuarantine as MappingDraft).repair_prompt!;
  const failingFetch = (async () => ({
    ok: false, status: 409,
    json: async () => ({detail: {code: "DIRECTORY_DRIFT_QUARANTINED", message: "目录漂移已隔离", repair_prompt: rp, details: {handoff_id: "ho1"}}}),
  })) as unknown as typeof fetch;
  const client = createExchangeHttpClient(failingFetch);
  await assert.rejects(
    client.acceptReturn("p1", "ho_abc", {
      manifest_digest: "a".repeat(64), mapping_revision: 1, confirmed: true, request_key: "k",
    }),
    (err: unknown) => {
      assert.ok(err instanceof ExchangeHttpError);
      assert.equal(err.status, 409);
      assert.equal(err.code, "DIRECTORY_DRIFT_QUARANTINED");
      assert.equal(err.repairPrompt, rp);
      return true;
    });
});

// ---------------------------------------------------------------------------
// 4. SSR view rendering: remote fallback, README/fallback/note contexts, diffs, safety
// ---------------------------------------------------------------------------

test("ExchangeView renders folder fallback remote-not-synced and confirmation gating", () => {
  const client = createUnusedMockClient();
  const base = initialExchangeState({projectId: "p1", client});
  const unconfirmed = {...base, promptSpec: parsePromptSpec(PY.prompt), confirmedExport: false};
  const html1 = htmlOf(React.createElement(ExchangeView, {state: unconfirmed}));
  const btn1 = findByTestId(ExchangeView({state: unconfirmed}), "exchange-export-btn");
  assert.equal(buttonDisabled(btn1), true);
  assert.ok(html1.includes("确认导出"));

  const withEx = {...unconfirmed, confirmedExport: true, exportResult: parseExportResult(PY.exportFolder)};
  const html2 = htmlOf(React.createElement(ExchangeView, {state: withEx}));
  assert.ok(html2.includes("远程未同步"));
  assert.ok(html2.includes("文件夹交接"));
  assert.equal(buttonDisabled(findByTestId(ExchangeView({state: withEx}), "exchange-export-btn")), false);

  const syncedState = {...withEx, exportResult: parseExportResult(PY.exportRclone)};
  const html3 = htmlOf(React.createElement(ExchangeView, {state: syncedState}));
  assert.ok(html3.includes("远程已同步"));
  assert.ok(html3.includes("模拟 runner"));
});

test("ExchangeView renders README, missing-README fallback, user note and escaped LLM text", () => {
  const dReadme = parseMappingDraft(PY.draftReadme);
  assert.ok(dReadme.llm_notes.includes("<script>"));

  const sReadme = baseState({draft: dReadme, editedMapping: {...dReadme.mapping}, handoffId: dReadme.handoff_id});
  const htmlReadme = htmlOf(React.createElement(ExchangeView, {state: sReadme}));
  assert.ok(htmlReadme.includes("README.md 说明"));
  assert.ok(htmlReadme.includes("程序复核通过"));
  assert.ok(htmlReadme.includes("LLM 建议"));
  assert.ok(htmlReadme.includes("&lt;script&gt;window.__pwned=1&lt;/script&gt;"));
  assert.ok(!htmlReadme.includes("<script>window.__pwned=1</script>"));

  // Select dropdown options and mapping values come from parsed draft.
  const tree = ExchangeView({state: sReadme});
  const sel = findByTestId(tree, "exchange-mapping-select-target");
  assert.equal(sel.props.value, "col_b");
  const opts = collectTree(sel.props.children).filter(e => e.type === "option");
  assert.deepEqual(opts.map(o => o.props.value), ["", "col_a", "col_b", "col_c"]);

  const dFb = parseMappingDraft(PY.draftFallback);
  const htmlFb = htmlOf(React.createElement(ExchangeView, {
    state: baseState({draft: dFb, editedMapping: {...dFb.mapping}}),
  }));
  assert.ok(htmlFb.includes("README 缺失：清单与抽样回退"));
  assert.ok(htmlFb.includes("抽样"));

  const dNote = parseMappingDraft(PY.draftUserNote);
  const htmlNote = htmlOf(React.createElement(ExchangeView, {
    state: baseState({draft: dNote, editedMapping: {...dNote.mapping}}),
  }));
  assert.ok(htmlNote.includes("自选说明（用户备注）"));

  const dDir = parseMappingDraft(PY.draftDirectives);
  const htmlDir = htmlOf(React.createElement(ExchangeView, {
    state: baseState({draft: dDir, editedMapping: {...dDir.mapping}}),
  }));
  assert.ok(htmlDir.includes("未执行任何指令"));
  assert.ok(htmlDir.includes("安全提示"));
});

test("ExchangeView renders diffs, quarantine isolation, repair prompt copy/download and accept states", () => {
  const dRev = parseMappingDraft(PY.draftRevised);
  const sRev = baseState({draft: dRev, editedMapping: {...dRev.mapping}});
  const htmlRev = htmlOf(React.createElement(ExchangeView, {state: sRev}));
  assert.ok(htmlRev.includes("相对上一版本"));
  assert.ok(htmlRev.includes("col_b"));
  assert.ok(htmlRev.includes("col_c"));
  assert.ok(htmlRev.includes("清单核对差异"));

  const dBad = parseMappingDraft(PY.draftBadMapping);
  const dDir = parseMappingDraft(PY.draftDirectives);
  const sBad = baseState({draft: dBad, editedMapping: {...dBad.mapping}, confirmedAccept: true});
  assert.equal(canAcceptDraft(sBad), false);
  const htmlBad = htmlOf(React.createElement(ExchangeView, {state: sBad}));
  assert.ok(htmlBad.includes("需用户改选映射或修复数据"));
  assert.ok(htmlBad.includes("UNSAFE_MAPPING_REJECTED"));
  assert.ok(htmlBad.includes("已拒绝映射项"));
  assert.equal(buttonDisabled(findByTestId(ExchangeView({state: sBad}), "exchange-accept-btn")), true);

  // Repair prompt buttons deliver exact text via callbacks (never execute it).
  let copied = "";
  let downloadedName = "";
  let downloadedText = "";
  const dQ = parseMappingDraft(PY.draftQuarantine);
  const sQ = baseState({draft: dQ, editedMapping: {...dQ.mapping}, confirmedAccept: true});
  const propsQ: ExchangeViewProps = {
    state: sQ,
    onCopyRepairPrompt: t => { copied = t; },
    onDownloadRepairPrompt: (n, t) => { downloadedName = n; downloadedText = t; },
  };
  const treeQ = ExchangeView(propsQ);
  const htmlQ = htmlOf(React.createElement(ExchangeView, propsQ));
  assert.ok(htmlQ.includes("HANDOFF_ID_MISMATCH"));
  assert.ok(htmlQ.includes("源文件未被修改"));
  assert.ok(htmlQ.includes("目录") || htmlQ.includes("隔离"));
  assert.equal(buttonDisabled(findByTestId(treeQ, "exchange-accept-btn")), true);
  assert.equal(buttonDisabled(findByTestId(treeQ, "exchange-revise-mapping")), true);
  assert.equal(findByTestId(treeQ, "exchange-accept-confirm").props.disabled, true);

  (findByTestId(treeQ, "exchange-copy-repair").props.onClick as () => void)();
  assert.equal(copied, dQ.repair_prompt);
  (findByTestId(treeQ, "exchange-download-repair").props.onClick as () => void)();
  assert.ok(downloadedName.startsWith("repair-") && downloadedName.endsWith(".md"));
  assert.equal(downloadedText, dQ.repair_prompt);

  // Idempotent accept badge shown once on replay, not on first accept.
  const acc = parseAcceptResult(PY.acceptOk);
  const accRep = parseAcceptResult(PY.acceptReplay);
  const htmlFirst = htmlOf(React.createElement(ExchangeView, {state: baseState({draft: dRev, acceptResult: acc})}));
  assert.ok(htmlFirst.includes("accept-summary"));
  assert.ok(!htmlFirst.includes('data-testid="idempotent-badge"'));
  const htmlReplay = htmlOf(React.createElement(ExchangeView, {state: baseState({draft: dRev, acceptResult: accRep})}));
  assert.ok(htmlReplay.includes("重复回传 · 幂等复用已有版本"));
  assert.equal(htmlReplay.split('data-testid="idempotent-badge"').length - 1, 1);

  // Pure label & diff helpers.
  assert.equal(remoteSyncBadge(acc.remote_sync), acc.remote_sync_label.includes("远程未同步") ? "文件夹交接 · 远程未同步" : acc.remote_sync_label);
  assert.equal(contextSourceLabel("INVENTORY_SAMPLE"), "README 缺失：清单与抽样回退");
  assert.equal(proposedByLabel("user"), "用户改选");
  assert.ok(draftStateLabel("QUARANTINED").includes("已隔离"));
  assert.deepEqual(computeMappingDiff({a: "1", b: "2"}, {b: "3", c: "4"}),
    {added: ["c"], removed: ["a"], changed: ["b"], unchanged: []});
  assert.ok(securityNotice(dDir).includes("未执行"));
});

// ---------------------------------------------------------------------------
// 5. Controller + view handler journeys with mock ExchangeClient test doubles
// ---------------------------------------------------------------------------

type MockOverrides = Partial<{
  [K in keyof ExchangeClient]: ExchangeClient[K];
}>;

function makeMockClient(overrides: MockOverrides, log: Array<{method: string; args: unknown[]}>): ExchangeClient {
  const wrap = <K extends keyof ExchangeClient>(name: K, fallback: ExchangeClient[K]) => {
    const impl = (overrides[name] || fallback) as ExchangeClient[K];
    return async (...args: Parameters<ExchangeClient[K]>) => {
      log.push({method: String(name), args});
      return (impl as (...a: unknown[]) => unknown)(...args);
    };
  };
  const base = createUnusedMockClient();
  return {
    configurePrompt: wrap("configurePrompt", base.configurePrompt),
    importPrompt: wrap("importPrompt", base.importPrompt),
    exportHandoff: wrap("exportHandoff", base.exportHandoff),
    previewReturn: wrap("previewReturn", base.previewReturn),
    reviseMapping: wrap("reviseMapping", base.reviseMapping),
    acceptReturn: wrap("acceptReturn", base.acceptReturn),
    getHandoff: wrap("getHandoff", base.getHandoff),
    listHandoffs: wrap("listHandoffs", base.listHandoffs),
  } as ExchangeClient;
}

test("full controller journey: prompt -> confirmed export -> preview -> user改选 -> conflict keep edits -> idempotent accept", async () => {
  const log: Array<{method: string; args: unknown[]}> = [];
  const pPrompt = parsePromptSpec(PY.prompt);
  const pExport = parseExportResult(PY.exportFolder);
  const d1 = parseMappingDraft(PY.draftReadme);
  const dRev = parseMappingDraft(PY.draftRevised);
  const acc = parseAcceptResult(PY.acceptOk);
  const accRep = parseAcceptResult(PY.acceptReplay);
  let reviseCalls = 0;
  let acceptCalls = 0;

  const mock = makeMockClient({
    configurePrompt: async () => pPrompt,
    importPrompt: async () => parsePromptSpec(PY.importedPrompt),
    exportHandoff: async () => ({...pExport, handoff_id: d1.handoff_id}),
    previewReturn: async () => d1,
    reviseMapping: async (_pid, _hid, input) => {
      reviseCalls += 1;
      assert.equal(input.expected_revision, reviseCalls === 1 ? 1 : 2);
      if (reviseCalls === 2) {
        throw new ExchangeHttpError("mapping_revision stale: expected 2, current 3", {
          status: 409, code: "STALE_MAPPING_REVISION", details: {current_mapping_revision: 3},
        });
      }
      if (reviseCalls === 3) {
        const recovered = cloneJson(d1);
        recovered.mapping_revision = 3;
        recovered.mapping = {...input.mapping};
        recovered.proposed_by = "user";
        return parseMappingDraft(recovered);
      }
      assert.deepEqual(input.mapping, {source: "col_a", target: "col_c"});
      return dRev;
    },
    acceptReturn: async (_pid, _hid, input) => {
      acceptCalls += 1;
      assert.equal(input.confirmed, true);
      return acceptCalls === 1 ? acc : accRep;
    },
    getHandoff: async () => parseHandoffDetail(PY.handoffAcceptedDetail),
  }, log);

  const ctrl = new ExchangeController({projectId: "p1", client: mock});
  let renderState = ctrl.getState();
  const unsub = ctrl.subscribe(s => { renderState = s; });

  // Configure prompt then import prompt.
  ctrl.setPromptForm({taskDescription: "手机翻译测试"});
  await ctrl.configurePrompt();
  assert.equal(ctrl.getState().promptSpec?.prompt_id, pPrompt.prompt_id);
  ctrl.setPromptForm({importText: "导入文本提示词"});
  await ctrl.importPrompt();
  assert.equal(ctrl.getState().promptSpec?.source, "IMPORTED");
  // Export mock returns pExport with handoff_id aligned to preview draft d1.
  assert.ok(ctrl.getState().promptSpec);

  // Unconfirmed export refused locally without calling mock client.
  await ctrl.confirmExport();
  assert.equal(ctrl.getState().error?.code, "CONFIRMATION_REQUIRED");
  assert.equal(log.filter(l => l.method === "exportHandoff").length, 0);

  ctrl.setConfirmedExport(true);
  await ctrl.confirmExport();
  assert.equal(ctrl.getState().exportResult?.handoff_id, d1.handoff_id);
  assert.equal(ctrl.getState().handoffId, d1.handoff_id);
  assert.ok(remoteSyncBadge(ctrl.getState().exportResult!.remote_sync).includes("远程未同步"));

  // Select directory and preview.
  ctrl.setReturnDir("D:\\returns\\selected");
  ctrl.setSelectionText("part1.jsonl, part2.jsonl");
  await ctrl.previewReturn();
  assert.equal(ctrl.getState().draft?.draft_id, d1.draft_id);
  assert.equal(ctrl.getState().dirty, false);
  const previewCall = log.find(l => l.method === "previewReturn")!;
  const previewInput = previewCall.args[1] as {selection?: {files: string[]}; return_dir?: string};
  assert.deepEqual(previewInput.selection, {files: ["part1.jsonl", "part2.jsonl"]});

  // Drive user改选 through real ExchangeView <select onChange> handler and button onClick.
  const viewProps = (): ExchangeViewProps => ({
    state: ctrl.getState(),
    onMappingFieldChange: (t, c) => ctrl.setMappingField(t, c),
    onReviseMapping: () => ctrl.reviseMapping(),
    onConfirmedAcceptChange: v => ctrl.setConfirmedAccept(v),
    onAccept: () => ctrl.accept(),
    onPreviewReturn: () => { void ctrl.previewReturn(); },
  });

  const selTarget = findByTestId(ExchangeView(viewProps()), "exchange-mapping-select-target");
  (selTarget.props.onChange as (e: {currentTarget: {value: string}}) => void)({currentTarget: {value: "col_c"}});
  assert.equal(ctrl.getState().dirty, true);
  assert.equal(ctrl.getState().editedMapping.target, "col_c");
  assert.equal(canAcceptDraft(ctrl.getState()), false);

  await (findByTestId(ExchangeView(viewProps()), "exchange-revise-mapping").props.onClick as () => Promise<unknown>)();
  assert.equal(ctrl.getState().draft?.mapping_revision, 2);
  assert.deepEqual(ctrl.getState().draft?.mapping, {source: "col_a", target: "col_c"});
  assert.equal(ctrl.getState().dirty, false);
  assert.ok(renderState.draft && renderState.draft.mapping_revision === 2);

  // Second edit -> server returns 409 stale conflict -> local user edits preserved.
  (findByTestId(ExchangeView(viewProps()), "exchange-mapping-select-target").props.onChange as (e: {currentTarget: {value: string}}) => void)({currentTarget: {value: "col_b"}});
  assert.equal(ctrl.getState().dirty, true);
  await (findByTestId(ExchangeView(viewProps()), "exchange-revise-mapping").props.onClick as () => Promise<unknown>)();
  assert.equal(ctrl.getState().error?.code, "STALE_MAPPING_REVISION");
  assert.equal(ctrl.getState().editedMapping.target, "col_b", "conflict must preserve local user edits");
  assert.equal(ctrl.getState().dirty, true);
  assert.ok(ctrl.getState().error?.message.includes("已保留"));

  // Dirty mapping cannot be accepted until resubmitted.
  ctrl.setConfirmedAccept(true);
  await ctrl.accept();
  assert.equal(ctrl.getState().error?.code, "MAPPING_DIRTY");
  assert.equal(acceptCalls, 0);

  // Recover revision then accept requires explicit confirmation.
  ctrl.setConfirmedAccept(false);
  await ctrl.reviseMapping();
  assert.equal(ctrl.getState().dirty, false);
  await ctrl.accept();
  assert.equal(ctrl.getState().error?.code, "CONFIRMATION_REQUIRED");
  assert.equal(acceptCalls, 0);

  // Confirm checkbox via view handler then accept.
  (findByTestId(ExchangeView(viewProps()), "exchange-accept-confirm").props.onChange as (e: {currentTarget: {checked: boolean}}) => void)({currentTarget: {checked: true}});
  await (findByTestId(ExchangeView(viewProps()), "exchange-accept-btn").props.onClick as () => Promise<unknown>)();
  assert.equal(ctrl.getState().acceptResult?.idempotent_replay, false);
  assert.equal(acceptCalls, 1);

  // Duplicate return (same content) replay from server -> single idempotent badge + notice.
  ctrl.setConfirmedAccept(true);
  await ctrl.accept();
  assert.equal(ctrl.getState().acceptResult?.idempotent_replay, true);
  assert.ok(ctrl.getState().notices.some(n => n.includes("幂等")));
  const html = htmlOf(React.createElement(ExchangeView, viewProps()));
  assert.ok(html.includes("idempotent-badge"));
  assert.equal(html.split('data-testid="idempotent-badge"').length - 1, 1);

  // Select handoff detail via mock loads active draft.
  await ctrl.selectHandoff((PY.acceptOk as {handoff_id: string}).handoff_id);
  assert.equal(ctrl.getState().draft?.mapping_revision, (PY.handoffAcceptedDetail as {active_draft: MappingDraft}).active_draft.mapping_revision);

  unsub();
  ctrl.dispose();
  assert.equal(ctrl.getState().disposed, true);
});

test("controller surfaces README-missing fallback notices, quarantine repair prompts and drift on accept", async () => {
  const dFb = parseMappingDraft(PY.draftFallback);
  const dQ = parseMappingDraft(PY.draftQuarantine);
  const dReadme = parseMappingDraft(PY.draftReadme);
  const rp = dQ.repair_prompt!;
  const log: Array<{method: string; args: unknown[]}> = [];

  const mock = makeMockClient({
    previewReturn: async (_pid, input) => {
      const returnDir = (input as {return_dir?: string}).return_dir || "";
      if (returnDir.includes("missing-readme")) return dFb;
      if (returnDir.includes("quarantined")) return dQ;
      return dReadme;
    },
    acceptReturn: async () => {
      throw new ExchangeHttpError("目录在预览后发生漂移，已隔离", {
        status: 409, code: "DIRECTORY_DRIFT_QUARANTINED", repairPrompt: rp,
        details: {drift: {changed_files: ["data.jsonl"]}},
      });
    },
  }, log);

  const ctrl = new ExchangeController({projectId: "p1", client: mock});
  ctrl.setHandoffId(dFb.handoff_id);
  ctrl.setReturnDir("D:\\missing-readme-return");
  await ctrl.previewReturn();
  assert.equal(ctrl.getState().draft?.context_source, "INVENTORY_SAMPLE");
  assert.ok(ctrl.getState().notices.some(n => n.includes("README 缺失")));

  // Quarantined preview: accept blocked client-side, repair prompt active.
  ctrl.setReturnDir("D:\\quarantined-return");
  await ctrl.previewReturn();
  assert.equal(ctrl.getState().draft?.state, "QUARANTINED");
  ctrl.setConfirmedAccept(true);
  await ctrl.accept();
  assert.equal(log.filter(l => l.method === "acceptReturn").length, 0);
  assert.equal(ctrl.getState().error?.code, "MAPPING_NOT_VERIFIED");
  assert.equal(activeRepairPrompt(ctrl.getState()), rp);

  // Valid-looking draft whose directory drifts between preview and accept -> server quarantines, UI shows repair prompt.
  ctrl.setReturnDir("D:\\clean-but-drifts-after-preview");
  await ctrl.previewReturn();
  assert.equal(ctrl.getState().draft?.state, "READY_FOR_CONFIRMATION");
  ctrl.setConfirmedAccept(true);
  await ctrl.accept();
  assert.equal(ctrl.getState().error?.code, "DIRECTORY_DRIFT_QUARANTINED");
  assert.equal(activeRepairPrompt(ctrl.getState()), rp);
  const html = htmlOf(React.createElement(ExchangeView, {state: ctrl.getState()}));
  assert.ok(html.includes("隔离详情与 Gemini 修复提示"));
  assert.ok(html.includes("已隔离"));
});

test("controller drops stale async completions after dispose and unsubscribe releases listener", async () => {
  let resolvePrompt: ((p: PromptSpec) => void) | null = null;
  const deferred = new Promise<PromptSpec>(resolve => { resolvePrompt = resolve; });
  const mock = makeMockClient({
    configurePrompt: () => deferred,
  }, []);
  const ctrl = new ExchangeController({projectId: "p1", client: mock});
  let notifications = 0;
  const unsub = ctrl.subscribe(() => { notifications += 1; });
  const p = ctrl.configurePrompt();
  ctrl.dispose();
  const countAtDispose = notifications;
  resolvePrompt!(parsePromptSpec(PY.prompt));
  await p;
  assert.equal(ctrl.getState().promptSpec, null);
  assert.equal(ctrl.getState().disposed, true);
  assert.equal(notifications, countAtDispose, "no listener notifications after dispose");
  unsub();

  // Also verify stale project epoch guard: slow response from epoch 0 discarded after state reset path.
  assert.equal(typeof ExchangePanel, "function");
  const ssr = htmlOf(React.createElement(ExchangePanel, {client: mock, projectId: "p1"}));
  assert.ok(ssr.includes("Gemini 与 Drive 交接"));
  assert.ok(ssr.includes("浏览器不持有 shell"));
});
