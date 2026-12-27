/**
 * R6 07A environment panel views and stateful container.
 *
 * Coordinator integration (owned by integration agent, not modified here):
 * - Mount <EnvironmentPanel project={current?.id ?? null} client={envClient}/> on
 *   route.page === "environments", or <EnvironmentSettingsPanel .../> in settings.
 * - Pass client from createEnvironmentClient() (or a custom EnvironmentClient).
 */
import {useCallback, useEffect, useMemo, useReducer, useRef} from "react";
import {Alert, Button, Card, Col, Descriptions, Empty, Input, Row, Select, Space, Spin, Tag, Typography} from "antd";
import type {ReactNode} from "react";
import {createEnvironmentClient} from "./client.ts";
import type {EnvironmentClient} from "./client.ts";
import {
  createEnvironmentsController, environmentsInitialState, environmentsReducer, visibleSnapshot,
} from "./controller.ts";
import type {EnvironmentDraft, EnvironmentsActions, EnvironmentsState} from "./controller.ts";
import {
  domainLabel, evaluateSnapshot, filterEnvironmentItems, formatBytes, formatTimestamp, isObj, reasonLabel,
} from "./types.ts";
import type {CapabilitySnapshot} from "./types.ts";

const strOf = (v: unknown, fallback = "未知"): string => typeof v === "string" && v.trim() ? v : fallback;
const numOf = (v: unknown): number | null => typeof v === "number" && Number.isFinite(v) ? v : null;
const objItems = (v: unknown): Array<Record<string, unknown>> => Array.isArray(v) ? v.filter(isObj) : [];

function sectionTag(state: "OBSERVED" | "UNKNOWN") {
  return <Tag color={state === "OBSERVED" ? "blue" : "orange"}>{state}</Tag>;
}

export function CapabilitySnapshotView({snapshot, nowSeconds}: {
  snapshot: CapabilitySnapshot | null | undefined;
  nowSeconds?: number;
}) {
  const view = evaluateSnapshot(snapshot ?? null, nowSeconds);
  const devices = objItems(view.gpu.devices);
  const storageItems = objItems(view.storage.items);
  const cacheItems = objItems(view.cache.items);
  const packages = isObj(view.framework.packages) ? view.framework.packages : {};
  const packageEntries = Object.entries(packages).slice(0, 40);
  const reasonsText = view.reasons.length ? view.reasons.map(reasonLabel).join("；") : "未提供原因码";

  const cpuItems = [
    {key: "cpu_state", label: "观测状态", children: sectionTag(view.cpu.state)},
    {key: "cpu_model", label: "CPU 型号", children: strOf(view.cpu.model)},
    {key: "cpu_arch", label: "架构", children: strOf(view.cpu.machine)},
    {key: "cpu_logical", label: "逻辑核数", children: numOf(view.cpu.logical_cores) ?? "未知"},
    {key: "cpu_physical", label: "物理核数", children: numOf(view.cpu.physical_cores) ?? "未知"},
    {key: "cpu_ram", label: "内存（可用/总量）", children: `${formatBytes(numOf(view.cpu.ram_available_bytes))} / ${formatBytes(numOf(view.cpu.ram_total_bytes))}`},
    {key: "cpu_cache", label: "CPU 缓存", children: strOf(view.cpu.cache_size)},
  ];

  const driverItems = [
    {key: "drv_state", label: "观测状态", children: sectionTag(view.driver.state)},
    {key: "drv_ver", label: "NVIDIA 驱动版本", children: strOf(view.driver.nvidia_driver_version)},
    {key: "drv_cuda", label: "驱动支持 CUDA 版本", children: strOf(view.driver.cuda_driver_version)},
    {
      key: "drv_os", label: "操作系统",
      children: view.driver.os_system ? `${strOf(view.driver.os_system)} ${strOf(view.driver.os_release, "")}`.trim() : "未知",
    },
  ];

  const frameworkItems = [
    {key: "fw_state", label: "观测状态", children: sectionTag(view.framework.state)},
    {key: "fw_py", label: "Python 版本", children: strOf(view.framework.python_version)},
    {key: "fw_torch", label: "torch 版本 / CUDA 运行时", children: `${strOf(view.gpu.torch_version ?? (isObj(packages.torch) ? packages.torch.version : null))} / ${strOf(view.gpu.torch_cuda_version)}`},
    {
      key: "fw_matrix", label: "必需依赖矩阵",
      children: view.framework.all_required_ok === true
        ? <Tag color="green">PASS</Tag>
        : view.framework.state === "OBSERVED" ? <Tag color="orange">HOLD / 需检查</Tag> : <Tag>未知</Tag>,
    },
  ];

  const headTags: ReactNode = (
    <Space wrap size={4}>
      <Tag color={view.state === "READY" ? "green" : "orange"}>{view.state}</Tag>
      <Tag>{view.status}</Tag>
      <Tag>能力级别: {view.capability_level}</Tag>
      <Tag color={view.stale ? "orange" : "default"}>stale: {view.stale ? "true（已过期）" : "false（新鲜）"}</Tag>
      <Tag>CUDA: {view.cuda_available === null ? "未知" : view.cuda_available ? "可用" : "不可用"}</Tag>
    </Space>
  );

  return (
    <Card size="small" title="能力快照 CapabilitySnapshot" extra={headTags} className="environment-capability-snapshot">
      <Space direction="vertical" size="small" style={{width: "100%"}}>
        <Descriptions size="small" column={2} items={[
          {key: "sampled", label: "采样时间", children: `${formatTimestamp(view.sampled_at)}${view.sampled_at !== null ? `（epoch ${view.sampled_at}）` : "（sampled_at=null）"}`},
          {key: "ttl", label: "TTL / 年龄(秒)", children: `${view.ttl_seconds}s / ${view.age_seconds === null ? "未知" : view.age_seconds.toFixed(2)}`},
          {key: "ref", label: "环境版本", children: view.ref ? `rev ${view.ref.revision} · ${view.ref.digest.slice(0, 12)}…` : "无 EnvironmentRef"},
          {key: "scope", label: "scope", children: view.scope},
        ]}/>
        {view.state !== "READY" || view.status === "UNKNOWN"
          ? <Alert type="warning" showIcon message={`${view.status} / ${view.state}：当前快照不可作为执行准入依据`} description={reasonsText}/>
          : view.reasons.length ? <Alert type="info" showIcon message={reasonsText}/> : null}
        <div>
          <Typography.Text strong>未验证项（unverified）：</Typography.Text>
          {view.unverified.length
            ? view.unverified.map(d => <Tag key={d} color="orange">{domainLabel(d)}({d})</Tag>)
            : <Typography.Text type="secondary">无未验证项（仅表示本次观测字段已返回，不等于训练授权）</Typography.Text>}
        </div>
        <Row gutter={[12, 12]}>
          <Col xs={24} md={12}><Card size="small" title="CPU" extra={sectionTag(view.cpu.state)}>
            <Descriptions size="small" column={1} items={cpuItems}/>
          </Card></Col>
          <Col xs={24} md={12}><Card size="small" title="GPU" extra={sectionTag(view.gpu.state)}>
            {view.gpu.state !== "OBSERVED" ? <Typography.Text type="secondary">GPU 能力未知（未观测或快照已过期）</Typography.Text> : null}
            {view.gpu.state === "OBSERVED" && !devices.length ? <Typography.Text type="secondary">设备数 0 或无可识别 GPU；CUDA 不可用时不推断可训练。</Typography.Text> : null}
            <Space direction="vertical" size={8} style={{width: "100%"}}>
              {devices.map((d, idx) => (
                <Card size="small" key={String(d.uuid ?? d.index ?? idx)} type="inner" title={strOf(d.name, "GPU 型号未知")}>
                  <div>设备 UUID：<code>{strOf(d.uuid)}</code> · index: {numOf(d.index) ?? "未知"}</div>
                  <div>算力（compute capability）：{Array.isArray(d.capability) ? (d.capability as unknown[]).join(".") : "未知"} · 驱动：{strOf(d.driver_version)}</div>
                  <div>显存（空闲/总量）：{formatBytes(numOf(d.free_memory_bytes))} / {formatBytes(numOf(d.total_memory_bytes))}</div>
                </Card>
              ))}
            </Space>
          </Card></Col>
          <Col xs={24} md={12}><Card size="small" title="存储" extra={sectionTag(view.storage.state)}>
            {view.storage.state !== "OBSERVED" ? <Typography.Text type="secondary">存储状态未知（未验证或已过期）</Typography.Text> : null}
            {view.storage.state === "OBSERVED" && !storageItems.length ? <Typography.Text type="secondary">未报告存储路径</Typography.Text> : null}
            <Space direction="vertical" size={4} style={{width: "100%"}}>
              {storageItems.map((it, idx) => (
                <div key={`${String(it.role)}-${idx}`}>
                  <Tag>{strOf(it.role)}</Tag> <Typography.Text code>{strOf(it.path)}</Typography.Text>{" "}
                  {it.exists === true ? <Tag color="green">存在</Tag> : it.exists === false ? <Tag color="orange">不存在</Tag> : <Tag>未知</Tag>}
                  <div>可用 {formatBytes(numOf(it.free_bytes))} / 总量 {formatBytes(numOf(it.total_bytes))} · 可写 {it.writable === true ? "是" : it.writable === false ? "否" : "未知"}</div>
                </div>
              ))}
            </Space>
          </Card></Col>
          <Col xs={24} md={12}><Card size="small" title="缓存" extra={sectionTag(view.cache.state)}>
            {view.cache.state !== "OBSERVED" ? <Typography.Text type="secondary">缓存状态未知（未验证或已过期）</Typography.Text> : null}
            {view.cache.state === "OBSERVED" && !cacheItems.length ? <Typography.Text type="secondary">未报告缓存目录</Typography.Text> : null}
            <Space direction="vertical" size={4} style={{width: "100%"}}>
              {cacheItems.map((it, idx) => (
                <div key={`${String(it.name)}-${idx}`}>
                  <Tag>{strOf(it.name)}</Tag> <Typography.Text code>{strOf(it.path)}</Typography.Text>
                  <div>占用 {formatBytes(numOf(it.size_bytes))}{it.size_complete === false ? "（部分统计，非全量）" : ""} · 所在文件系统可用 {formatBytes(numOf(it.free_bytes))}</div>
                </div>
              ))}
            </Space>
          </Card></Col>
          <Col xs={24} md={12}><Card size="small" title="驱动" extra={sectionTag(view.driver.state)}>
            <Descriptions size="small" column={1} items={driverItems}/>
          </Card></Col>
          <Col xs={24} md={12}><Card size="small" title="框架" extra={sectionTag(view.framework.state)}>
            <Descriptions size="small" column={1} items={frameworkItems}/>
            {packageEntries.length ? <details><summary>依赖包版本明细（{packageEntries.length}）</summary>
              {packageEntries.map(([name, entry]) => (
                <div key={name}>
                  {name}: {isObj(entry) ? strOf(entry.version, "未安装/未知") : "未知"} {isObj(entry) && typeof entry.state === "string" ? <Tag>{entry.state}</Tag> : null}
                </div>
              ))}
            </details> : null}
          </Card></Col>
        </Row>
        <Card size="small" title="探测进程与退出证据（exit）">
          {view.exit ? (
            <div>
              <div>
                退出码：<strong>{view.exit.returncode === null ? "无（未正常退出）" : view.exit.returncode}</strong> ·
                超时：{view.exit.timed_out ? "是" : "否"} · 耗时：{view.exit.duration_ms} ms · 传输：{strOf(view.exit.transport ?? view.transport)}
              </div>
              {view.exit.stderr_tail ? <Typography.Paragraph type="secondary" style={{marginBottom: 4}}>stderr 尾部：{view.exit.stderr_tail}</Typography.Paragraph> : null}
              <details><summary>受控 argv（list 形式，shell=False，脚本经 stdin 传入短子进程）</summary>
                <pre style={{whiteSpace: "pre-wrap", wordBreak: "break-all", marginBottom: 0}}>{(view.exit.argv ?? []).join(" ")}</pre>
              </details>
            </div>
          ) : <Typography.Text type="secondary">未执行探测子进程（无退出回执）</Typography.Text>}
        </Card>
      </Space>
    </Card>
  );
}

export type EnvironmentConnectionFormViewProps = {
  project: string | null;
  draft: EnvironmentDraft;
  fieldError: {field: string; reason: string} | null;
  busy: boolean;
  disabled: boolean;
  onDraftChange: (field: keyof EnvironmentDraft, value: string) => void;
  onTransportChange: (transport: "local" | "ssh") => void;
  onSubmit: () => void;
  onCancel?: () => void;
};

function Field({label, children, hint}: {label: string; children: ReactNode; hint?: string}) {
  return (
    <div style={{marginBottom: 8}}>
      <div><Typography.Text strong>{label}</Typography.Text></div>
      {children}
      {hint ? <Typography.Paragraph type="secondary" style={{fontSize: 12, marginBottom: 0}}>{hint}</Typography.Paragraph> : null}
    </div>
  );
}

export function EnvironmentConnectionFormView(props: EnvironmentConnectionFormViewProps) {
  const {draft} = props;
  const local = draft.transport === "local";
  return (
    <Card size="small" title="登记 / 更新环境连接引用" className="environment-connection-form">
      <Space direction="vertical" size="small" style={{width: "100%"}}>
        <Alert type="info" showIcon
          message="仅管理连接引用，密钥不进入浏览器或数据库明文（无裸密钥）"
          description="SSH 使用 ~/.ssh/config Host 别名或主机名引用，密钥通过服务端密钥文件绝对路径（identity_file）引用，BatchMode=yes 禁止交互密码提示。"/>
        {props.fieldError ? <Alert type="error" showIcon message={`字段 ${props.fieldError.field}：${props.fieldError.reason}`}/> : null}
        {!props.project ? <Alert type="warning" showIcon message="请先选择项目后再保存环境引用"/> : null}
        <Row gutter={[12, 0]}>
          <Col xs={24} md={8}>
            <Field label="环境 ID（字母开头，字母数字 _ -）">
              <Input aria-label="环境 ID" value={draft.id} onChange={e => props.onDraftChange("id", e.target.value)} maxLength={64} placeholder="如 local 或 lan200"/>
            </Field>
          </Col>
          <Col xs={24} md={8}>
            <Field label="显示名称">
              <Input aria-label="环境显示名称" value={draft.name} onChange={e => props.onDraftChange("name", e.target.value)} maxLength={80}/>
            </Field>
          </Col>
          <Col xs={24} md={8}>
            <Field label="连接方式">
              <Select aria-label="环境连接方式" value={draft.transport} style={{width: "100%"}}
                onChange={v => props.onTransportChange(v as "local" | "ssh")}
                options={[{value: "local", label: "本机（local）"}, {value: "ssh", label: "SSH 远端（ssh）"}]}/>
            </Field>
          </Col>
        </Row>
        {local ? (
          <Row gutter={[12, 0]}>
            <Col xs={24} md={12}>
              <Field label="Python 可执行文件引用（留空用服务端当前解释器）">
                <Input aria-label="Python 路径" value={draft.pythonExecutable} onChange={e => props.onDraftChange("pythonExecutable", e.target.value)} placeholder="/opt/venv/bin/python"/>
              </Field>
            </Col>
          </Row>
        ) : (
          <Row gutter={[12, 0]}>
            <Col xs={24} md={8}>
              <Field label="SSH 配置 Host 别名（与 hostname 二选一）" hint="引用 ~/.ssh/config 中的 Host，例如 lan200">
                <Input aria-label="SSH Host 别名" value={draft.hostAlias} onChange={e => props.onDraftChange("hostAlias", e.target.value)} placeholder="lan200"/>
              </Field>
            </Col>
            <Col xs={24} md={8}>
              <Field label="远端 hostname / IPv4（与 Host 别名二选一）">
                <Input aria-label="远端 hostname" value={draft.hostname} onChange={e => props.onDraftChange("hostname", e.target.value)} placeholder="192.168.100.200"/>
              </Field>
            </Col>
            <Col xs={24} md={4}>
              <Field label="SSH 用户">
                <Input aria-label="SSH 用户" value={draft.user} onChange={e => props.onDraftChange("user", e.target.value)} placeholder="cc"/>
              </Field>
            </Col>
            <Col xs={24} md={4}>
              <Field label="SSH 端口（1-65535）">
                <Input aria-label="SSH 端口" value={draft.portText} onChange={e => props.onDraftChange("portText", e.target.value)} placeholder="22"/>
              </Field>
            </Col>
            <Col xs={24} md={12}>
              <Field label="密钥文件路径（身份文件 identity_file 绝对路径引用）" hint="只填服务端路径，例如 /home/cc/.ssh/id_ed25519；严禁粘贴私钥内容">
                <Input aria-label="身份文件路径引用" value={draft.identityFile} onChange={e => props.onDraftChange("identityFile", e.target.value)}/>
              </Field>
            </Col>
            <Col xs={24} md={12}>
              <Field label="SSH config 文件路径引用（可选 -F）">
                <Input aria-label="SSH config 路径引用" value={draft.configFile} onChange={e => props.onDraftChange("configFile", e.target.value)} placeholder="/home/cc/.ssh/config"/>
              </Field>
            </Col>
            <Col xs={24} md={12}>
              <Field label="ProxyJump 跳转引用（可选，aliyun-sg 等仅作跳转）">
                <Input aria-label="ProxyJump 引用" value={draft.proxyJump} onChange={e => props.onDraftChange("proxyJump", e.target.value)} placeholder="jumpuser@aliyun-sg:22"/>
              </Field>
            </Col>
            <Col xs={24} md={12}>
              <Field label="远端 Python 引用（remote_python）">
                <Input aria-label="远端 Python" value={draft.remotePython} onChange={e => props.onDraftChange("remotePython", e.target.value)} placeholder="python3 或 /opt/venv/bin/python"/>
              </Field>
            </Col>
          </Row>
        )}
        <Row gutter={[12, 0]}>
          <Col xs={24} md={12}>
            <Field label={local ? "存储路径（role=/abs/path，每行一个）" : "远端存储路径（role=/abs/path，每行一个）"}>
              <Input.TextArea aria-label="存储路径列表" rows={2} value={draft.storageText} onChange={e => props.onDraftChange("storageText", e.target.value)} placeholder="workspace=/srv/xmodel"/>
            </Field>
          </Col>
          <Col xs={24} md={12}>
            <Field label={local ? "缓存路径（name=/abs/path，每行一个）" : "远端缓存路径（name=/abs/path，每行一个）"}>
              <Input.TextArea aria-label="缓存路径列表" rows={2} value={draft.cacheText} onChange={e => props.onDraftChange("cacheText", e.target.value)} placeholder="hf_cache=/srv/hf-cache"/>
            </Field>
          </Col>
        </Row>
        <Space wrap>
          <Button type="primary" loading={props.busy} disabled={props.disabled || !props.project} onClick={props.onSubmit}>保存环境引用</Button>
          {props.onCancel ? <Button onClick={props.onCancel}>收起表单</Button> : null}
        </Space>
      </Space>
    </Card>
  );
}

export type EnvironmentsViewProps = {
  state: EnvironmentsState;
  actions: EnvironmentsActions;
  nowSeconds?: number;
  disabled?: boolean;
};

export function EnvironmentsView({state, actions, nowSeconds, disabled = false}: EnvironmentsViewProps) {
  const visibleItems = filterEnvironmentItems(state.items, state.filterText, state.transportFilter, state.project);
  const selected = state.items.find(i => i.id === state.selectedId && (state.project === null || i.project_id === state.project)) ?? null;
  const selectedSnap = selected ? visibleSnapshot(state, selected.id, nowSeconds) : null;

  const connectionSummary = (item: EnvironmentRecordType): ReactNode => {
    const conn = isObj(item.connection) ? item.connection : {};
    if (item.transport === "ssh") {
      const ssh = isObj(conn.ssh) ? conn.ssh : {};
      const target = ssh.host_alias ? `Host 别名 ${String(ssh.host_alias)}` : `主机 ${strOf(ssh.hostname, "未记录")}`;
      return (
        <Descriptions size="small" column={1} items={[
          {key: "t", label: "目标", children: target},
          {key: "u", label: "用户 / 端口", children: `${strOf(ssh.user, "默认(ssh config)")} / ${numOf(ssh.port) ?? "默认(22/config)"}`},
          {key: "k", label: "密钥文件路径引用", children: ssh.identity_file ? strOf(ssh.identity_file) : "由 ssh config / agent 提供（未在浏览器读取）"},
          {key: "p", label: "远端 Python", children: strOf(ssh.remote_python, "python3")},
        ]}/>
      );
    }
    return (
      <Descriptions size="small" column={1} items={[
        {key: "py", label: "Python 引用", children: strOf(conn.python_executable, "默认（服务端 sys.executable）")},
        {key: "id", label: "环境 ID / revision", children: `${item.id} / rev ${item.revision}`},
      ]}/>
    );
  };

  return (
    <Space direction="vertical" size="middle" style={{width: "100%"}} className="environments-view">
      <Card title="环境列表" extra={<Tag>{state.project ? `项目 ${state.project}` : "未选项目"}</Tag>}>
        <Typography.Paragraph type="secondary">
          管理本机与 SSH 远端环境配置引用（无裸密钥）；本地及远端均通过短子进程独立探测，失败、断连、无 CUDA 或过期快照一律 UNKNOWN / HOLD。
        </Typography.Paragraph>
        <Space wrap size="small" style={{marginBottom: 12}}>
          <Input aria-label="环境过滤" placeholder="按名称或 ID 过滤" style={{width: 200}} maxLength={80}
            value={state.filterText} onChange={e => actions.setFilterText(e.target.value)}
            onPressEnter={() => void actions.refresh()}/>
          <Select aria-label="连接方式过滤" value={state.transportFilter} style={{minWidth: 130}}
            onChange={v => actions.setTransportFilter(v as "all" | "local" | "ssh")}
            options={[{value: "all", label: "全部方式"}, {value: "local", label: "本机 local"}, {value: "ssh", label: "SSH 远端"}]}/>
          <Button onClick={() => void actions.refresh()} loading={state.loading} disabled={disabled}>刷新 / 查询</Button>
          <Button type="primary" onClick={() => actions.setShowForm(!state.showForm)} disabled={disabled}>{state.showForm ? "收起登记表单" : "登记环境引用"}</Button>
        </Space>
        {state.project === null ? <Alert type="info" showIcon message="请先选择项目" description="选择项目后可浏览、登记并探测该项目的本地或 SSH 环境；跨项目环境不可见。"/> : null}
        {state.error ? <Alert type="error" showIcon message={state.error} description="未完成的操作不会被视为成功。"
          action={<Button size="small" onClick={() => void actions.refresh()}>重试加载</Button>}/> : null}
        {state.notice ? <Alert type="info" showIcon message={state.notice}/> : null}
        {state.loading ? <div role="status" className="loading"><Spin/> 正在读取环境列表</div> : null}
        {state.showForm ? (
          <EnvironmentConnectionFormView
            project={state.project} draft={state.draft} fieldError={state.fieldError}
            busy={state.registering} disabled={disabled}
            onDraftChange={actions.updateDraft} onTransportChange={actions.setDraftTransport}
            onSubmit={() => { void actions.submitDraft(); }} onCancel={() => actions.setShowForm(false)}/>
        ) : state.fieldError ? <Alert type="error" showIcon message={`字段 ${state.fieldError.field}：${state.fieldError.reason}`}/> : null}
      </Card>

      <Row gutter={[16, 16]}>
        <Col xs={24} md={10} lg={9}>
          <Card size="small" title={`环境（${visibleItems.length}）`}>
            {!state.loading && visibleItems.length === 0 ? (
              <Space direction="vertical" style={{width: "100%"}}>
                <Empty description={state.items.length ? "无符合过滤条件的环境" : "当前项目暂无环境连接引用；不会推断 GPU 可用。可登记本机或 SSH 配置引用。"}/>
                <div><Tag color="orange">HOLD</Tag><Tag>UNKNOWN</Tag> 当前无已验证环境能力快照</div>
              </Space>
            ) : (
              <Space direction="vertical" size="small" style={{width: "100%"}} role="list">
                {visibleItems.map(item => {
                  const snap = visibleSnapshot(state, item.id, nowSeconds);
                  return (
                    <Card size="small" key={item.id} type={item.id === state.selectedId ? "inner" : undefined}
                      title={
                        <Space wrap size={4}>
                          <span>{item.name}</span>
                          <Tag>{item.transport === "ssh" ? "SSH" : "本机"}</Tag>
                          <Tag color={snap.state === "READY" ? "green" : "orange"}>{snap.state}</Tag>
                          <Tag>{snap.capability_level}</Tag>
                          {snap.stale ? <Tag color="orange">stale</Tag> : null}
                        </Space>
                      }
                      extra={<Button type="link" size="small" onClick={() => void actions.select(item.id)} aria-label={`查看 ${item.id} 详情`}>详情</Button>}>
                      <div><Typography.Text type="secondary">id={item.id} · rev {item.revision} · 采样 {formatTimestamp(snap.sampled_at)}</Typography.Text></div>
                      <Space wrap style={{marginTop: 6}}>
                        <Button size="small" type="link" onClick={() => void actions.select(item.id)}>查看能力</Button>
                        <Button size="small" onClick={() => void actions.probe(item.id)} loading={state.probingId === item.id} disabled={disabled}>实时探测</Button>
                      </Space>
                    </Card>
                  );
                })}
              </Space>
            )}
            {state.nextCursor ? <Button style={{marginTop: 8}} onClick={() => void actions.loadMore()} loading={state.loadingMore}>加载更多</Button> : null}
          </Card>
        </Col>
        <Col xs={24} md={14} lg={15}>
          <Card size="small" title={selected ? `环境详情：${selected.name}` : "环境详情与能力快照"}
            extra={<Button type="primary" size="small" onClick={() => { if (selected) void actions.probe(selected.id); }}
              loading={selected !== null && state.probingId === selected.id} disabled={disabled || !selected || !state.project}>实时探测</Button>}>
            {selected ? (
              <Space direction="vertical" size="small" style={{width: "100%"}}>
                {connectionSummary(selected)}
                <Typography.Paragraph type="secondary" style={{marginBottom: 4}}>
                  点击「实时探测」触发服务端短子进程；API 进程不加载 torch/CUDA。探测只观察能力，不授权训练；设备 UUID 租约与运行准入由执行侧单独复核（07B/预检）。
                </Typography.Paragraph>
              </Space>
            ) : <Typography.Paragraph type="secondary">尚未选择环境；即使无环境也可浏览本页并登记配置引用。</Typography.Paragraph>}
          </Card>
          <div style={{marginTop: 12}}>
            <CapabilitySnapshotView snapshot={selectedSnap} nowSeconds={nowSeconds}/>
          </div>
        </Col>
      </Row>
    </Space>
  );
}

type EnvironmentRecordType = EnvironmentsState["items"][number];

export function EnvironmentPanel({project, client, disabled = false, nowSeconds, initialShowForm = false}: {
  project: string | null;
  client?: EnvironmentClient;
  disabled?: boolean;
  nowSeconds?: number;
  initialShowForm?: boolean;
}) {
  const resolvedClient = useMemo(() => client ?? createEnvironmentClient(), [client]);
  const [state, reactDispatch] = useReducer(environmentsReducer, environmentsInitialState(project, initialShowForm));
  const stateRef = useRef(state);
  stateRef.current = state;
  const dispatch = useCallback((action: Parameters<typeof environmentsReducer>[1]) => {
    stateRef.current = environmentsReducer(stateRef.current, action);
    reactDispatch(action);
  }, []);
  const controller = useMemo(
    () => createEnvironmentsController({project, client: resolvedClient, getState: () => stateRef.current, dispatch}),
    [project, resolvedClient, dispatch]);

  useEffect(() => {
    dispatch({type: "reset/project", project});
    void controller.refresh();
    return () => controller.dispose();
  }, [project, controller, dispatch]);

  return <EnvironmentsView state={state} actions={controller} nowSeconds={nowSeconds} disabled={disabled}/>;
}

export function EnvironmentSettingsPanel({project, client, disabled = false, nowSeconds}: {
  project: string | null;
  client?: EnvironmentClient;
  disabled?: boolean;
  nowSeconds?: number;
}) {
  return <EnvironmentPanel project={project} client={client} disabled={disabled} nowSeconds={nowSeconds} initialShowForm/>;
}
