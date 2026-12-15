import { useEffect, useRef, useState } from "react";
import { Alert, Button, Card, Col, ConfigProvider, Empty, Form, Input, Layout, Menu, Row, Select, Space, Spin, Table, Tag, Typography } from "antd";
import { httpClient, type ProjectInput, type Workspace, type WorkspaceClient } from "./api.ts";
import "./style.css";

const pages=[
  ["projects","项目工作区","创建或打开本地特化项目"],
  ["models","模型库","注册本地资产、筛选教师与学生模型"],
  ["data","数据管理","导入、预览、角色分组与匹配数据"],
  ["generation","教师生成","检查输入、生成覆盖与完成状态"],
  ["recipes","特化配方","选择配方并配置原生参数"],
  ["runs","运行管理","查看真实阶段状态、日志与检查点"],
  ["evaluation","评价与对比","查看方向质量、完成率与匹配预算"],
  ["artifacts","产物与经验","管理实际导出产物和历史经验"],
] as const;
const capabilityText={SUPPORTED:"已支持",PENDING:"待集成",UNSUPPORTED:"不支持"};
const resourceText={AVAILABLE:"可用",BUSY:"占用中",UNKNOWN:"未知"};
const defaultClient=httpClient();

export function App({client=defaultClient}:{client?:WorkspaceClient}){
  const [page,setPage]=useState("projects");
  const [workspace,setWorkspace]=useState<Workspace|null>(null);
  const [selected,setSelected]=useState<string|null>(null);
  const [loading,setLoading]=useState(true);
  const [error,setError]=useState<string|null>(null);
  const [creating,setCreating]=useState(false);
  const [form]=Form.useForm<ProjectInput>();
  const latest=useRef(0);
  const [revision,reload]=useState(0);
  useEffect(()=>{
    const epoch=++latest.current;
    const abort=new AbortController();
    setLoading(true);setError(null);
    client.workspace(abort.signal).then(w=>{
      if(epoch!==latest.current || abort.signal.aborted)return;
      setWorkspace(w);
      setSelected(old=>old&&w.projects.some(p=>p.id===old)?old:null);
    }).catch((e:unknown)=>{
      if(epoch!==latest.current || abort.signal.aborted)return;
      setWorkspace(null);setSelected(null);
      setError(e instanceof Error?e.message:"无法连接应用服务");
    }).finally(()=>{if(epoch===latest.current&&!abort.signal.aborted)setLoading(false)});
    return ()=>abort.abort();
  },[client,revision]);
  const current=workspace?.projects.find(p=>p.id===selected);
  const pageInfo=pages.find(p=>p[0]===page)??pages[0];
  const state=workspace?.capabilities[page]??"PENDING";
  async function create(values:ProjectInput){
    if(!workspace || loading || creating)return;
    setCreating(true);setError(null);
    try{
      const project=await client.createProject({name:values.name.trim(),domain:values.domain.trim()});
      setWorkspace(w=>w?{...w,projects:[...w.projects.filter(p=>p.id!==project.id),project]}:w);
      setSelected(project.id);form.resetFields();
    }catch(e){setError(e instanceof Error?e.message:"创建失败")}
    finally{setCreating(false)}
  }
  return <ConfigProvider theme={{token:{colorPrimary:"#245dce",borderRadius:8,fontFamily:"system-ui, sans-serif"}}}>
    <Layout className="shell">
      <Layout.Sider width={232} breakpoint="lg" collapsedWidth={72} theme="light">
        <div className="brand"><strong>xModel-Ext</strong><span>0.1.0 · 模型特化平台</span></div>
        <Menu mode="inline" selectedKeys={[page]} items={pages.map(([key,label])=>({key,label}))}
          onClick={({key})=>setPage(key)}/>
        <div className="sider-note">本地优先 · 不自动下载模型</div>
      </Layout.Sider>
      <Layout>
        <Layout.Header className="topbar">
          <Space wrap><Typography.Text strong>工作区</Typography.Text>
            <Select aria-label="当前项目" placeholder="选择项目" value={selected??undefined}
              options={(workspace?.projects??[]).map(p=>({value:p.id,label:p.name}))}
              onChange={setSelected} disabled={!workspace||loading||creating} className="project-select"/>
          </Space>
          <Space><Tag color={loading?"default":workspace?"success":"warning"}>{loading?"连接中":workspace?"服务已连接":"服务未连接"}</Tag>
          <Button onClick={()=>reload(n=>n+1)} disabled={loading||creating}>刷新</Button></Space>
        </Layout.Header>
        <Layout.Content className="content">
          <Typography.Title level={2}>{pageInfo[1]}</Typography.Title>
          <Typography.Paragraph type="secondary">{pageInfo[2]}</Typography.Paragraph>
          {error&&<Alert type="error" showIcon message={error} description="检查本地应用服务是否启动，确认同源 /api/v1 路由后重试。" action={<Button size="small" onClick={()=>reload(n=>n+1)}>重试</Button>}/>}
          {loading&&<div role="status" className="loading"><Spin/> 正在读取实际服务状态</div>}
          <Row gutter={[16,16]} className="resource-row">
            <Col xs={24} xl={16}><Card size="small" title="当前项目">{current?<><Typography.Text strong>{current.name}</Typography.Text><div>领域：{current.domain}</div></>:<Typography.Text type="secondary">尚未选择项目</Typography.Text>}</Card></Col>
            <Col xs={24} xl={8}><Card size="small" title="计算资源">{workspace?.resources.length?workspace.resources.map((r,i)=><div key={i}><Tag color={r.state==="AVAILABLE"?"success":r.state==="BUSY"?"warning":"default"}>{resourceText[r.state]}</Tag>{r.device} {r.detail}</div>):<Typography.Text type="secondary">尚无实际资源数据</Typography.Text>}</Card></Col>
          </Row>
          {page==="projects"?<Row gutter={[16,16]}>
            <Col xs={24} xl={16}><Card title="已有项目">
              <Table rowKey="id" dataSource={workspace?.projects??[]} pagination={false} size="middle"
                locale={{emptyText:<Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description={workspace?"暂无项目":"项目数据不可用"}/>}}
                columns={[{title:"名称",dataIndex:"name"},{title:"领域",dataIndex:"domain"},{title:"操作",render:(_,p)=><Button type="link" onClick={()=>{setSelected(p.id);setPage("models")}}>打开</Button>}]}/>
            </Card></Col>
            <Col xs={24} xl={8}><Card title="创建项目">
              <Form form={form} layout="vertical" onFinish={create} disabled={!workspace||loading||creating}>
                <Form.Item name="name" label="项目名称" rules={[{required:true,whitespace:true},{max:80}]}><Input maxLength={80}/></Form.Item>
                <Form.Item name="domain" label="特化领域" rules={[{required:true,whitespace:true},{max:120}]}><Input placeholder="例如：中缅翻译" maxLength={120}/></Form.Item>
                <Button type="primary" htmlType="submit" loading={creating} block>创建项目</Button>
              </Form><Typography.Paragraph type="secondary" className="hint">仅通过应用服务创建；不会自动获取模型或开始训练。</Typography.Paragraph>
            </Card></Col>
          </Row>:<Card title={<Space>{pageInfo[1]}<Tag color={state==="SUPPORTED"?"success":"default"}>{capabilityText[state]}</Tag></Space>}>
            {!current?<Empty description="请先创建或选择项目"/>:
             <Alert showIcon type="info" message={state==="UNSUPPORTED"?"当前后端不支持此功能":"功能界面待服务集成"} description="本阶段提供工作区与公共交互。真实工具操作、参数、结果和日志由应用服务接入后展示，不生成示例结果。"/>}
            {!current&&<Button onClick={()=>setPage("projects")}>返回项目</Button>}
            {page==="recipes"&&<Typography.Paragraph type="secondary" className="hint">教师辅助 LoRA 为首个目标配方；剪枝和量化尚未支持。</Typography.Paragraph>}
          </Card>}
          <Typography.Paragraph type="secondary" className="footer">未测量的质量、训练进度和资源数据保持未知。</Typography.Paragraph>
        </Layout.Content>
      </Layout>
    </Layout>
  </ConfigProvider>
}
