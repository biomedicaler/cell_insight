import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Button, Input, Space, Table } from "antd";
import { Link } from "react-router-dom";
import { request } from "../../api/client";
import { object, experimentsContract } from "../../api/types";
import { runList } from "../../api/workspace";
import { useUI } from "../../app/ui";
import { ApiFailure } from "../../components/ApiFailure";
import { ResourcePanel } from "../../components/ResourcePanel";
export function OverviewPage() {
  const token = useUI((s) => s.token),
    cache = useQueryClient();
  const [name, setName] = useState("");
  const runs = useQuery({
    queryKey: ["runs"],
    queryFn: () => request(token, "/runs?limit=10&offset=0", runList),
    enabled: !!token,
    refetchInterval: 3000,
  });
  const experiments = useQuery({
    queryKey: ["experiments"],
    queryFn: () =>
      request(token, "/experiments?limit=100&offset=0", experimentsContract),
    enabled: !!token,
  });
  const create = useMutation({
    mutationFn: () =>
      request(token, "/experiments", object, {
        name,
        description: "",
        tags: [],
      }),
    onSuccess: () => {
      setName("");
      void cache.invalidateQueries({ queryKey: ["experiments"] });
    },
  });
  return (
    <main className="page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">LOCAL TRAINING WORKSPACE</div>
          <h1>工作区概览</h1>
          <p className="muted">最近 Run、执行资源与基础 Experiment 分组。</p>
        </div>
        <Link to="/training/new">
          <Button type="primary">新建训练</Button>
        </Link>
      </div>
      {!token ? (
        <p>请连接本地后端以读取工作区。</p>
      ) : (
        <>
          <ResourcePanel token={token} />
          <section className="panel">
            <h2>最近 Run</h2>
            <ApiFailure error={runs.error} />
            <Table
              rowKey="id"
              pagination={false}
              dataSource={runs.data?.items}
              scroll={{ x: 600 }}
              columns={[
                {
                  title: "Run",
                  render: (_, r) => (
                    <Link to={`/runs/${r.id}`}>{r.id.slice(0, 8)}</Link>
                  ),
                },
                { title: "模型", dataIndex: "model_name" },
                { title: "状态", dataIndex: "status" },
                { title: "创建时间", dataIndex: "created_at" },
              ]}
            />
            <Link to="/training/tasks">查看所有任务与队列</Link>
          </section>
          <section className="panel">
            <h2>Experiment 分组</h2>
            <p className="muted">
              已有分组：{experiments.data?.items.map((e) => e.name).join("、")}
            </p>
            <Space>
              <Input
                aria-label="新 Experiment 名称"
                placeholder="新分组名称"
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
              <Button
                loading={create.isPending}
                disabled={!name.trim()}
                onClick={() => create.mutate()}
              >
                创建 Experiment
              </Button>
            </Space>
            <ApiFailure error={create.error ?? experiments.error} />
          </section>
        </>
      )}
    </main>
  );
}
