import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { Alert, Button, Input, Modal, Space, Spin, Empty } from "antd";
import { request } from "../../api/client";
import {
  presetContract,
  presetListContract,
  savedPresetContract,
  type ConfigurationInput,
} from "../../api/types";
import { Diagnostics } from "./PreflightPanel";
export function PresetPanel({
  token,
  configuration,
  disabled,
  onLoad,
}: {
  token: string;
  configuration?: ConfigurationInput;
  disabled: boolean;
  onLoad: (model: string, yaml: string, hash: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [offset, setOffset] = useState(0);
  const client = useQueryClient();
  const presets = useQuery({
    queryKey: ["presets", offset],
    queryFn: () =>
      request(
        token,
        `/configuration-presets?limit=20&offset=${offset}`,
        presetListContract,
      ),
    enabled: open,
  });
  const load = useMutation({
    mutationFn: (id: string) =>
      request(token, `/configuration-presets/${id}`, presetContract),
    onSuccess: (data) => {
      onLoad(
        data.metadata.model_name,
        data.yaml_text,
        data.metadata.schema_hash,
      );
      setOpen(false);
    },
  });
  const save = useMutation({
    mutationFn: () =>
      request(token, "/configuration-presets", savedPresetContract, {
        configuration,
        name,
        description,
        include_resume: false,
      }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["presets"] });
      setName("");
    },
  });
  return (
    <>
      <Button onClick={() => setOpen(true)}>配置模板</Button>
      <Modal
        width={680}
        title="配置模板 · Presets"
        open={open}
        onCancel={() => setOpen(false)}
        footer={null}
      >
        <p className="muted">
          模板是显式配置的不可变副本。加载替换当前草稿；Checkpoint
          恢复字段默认不写入模板。
        </p>
        <Space.Compact block>
          <Input
            aria-label="模板名称"
            placeholder="新模板名称"
            value={name}
            disabled={disabled}
            onChange={(e) => setName(e.target.value)}
          />
          <Button
            type="primary"
            loading={save.isPending}
            disabled={disabled || !configuration || !name.trim()}
            onClick={() => save.mutate()}
          >
            保存新模板
          </Button>
        </Space.Compact>
        <Input.TextArea
          aria-label="模板说明"
          placeholder="模板说明（可选）"
          value={description}
          onChange={(e) => setDescription(e.target.value)}
          disabled={disabled}
          className="spaced"
        />
        {save.data && (
          <Alert
            type="success"
            title="模板已保存"
            description={
              <>
                <Diagnostics items={save.data.warnings} />
                {save.data.omitted_paths.length > 0 && (
                  <p>已省略：{save.data.omitted_paths.join(", ")}</p>
                )}
              </>
            }
          />
        )}
        {presets.isPending ? (
          <Spin />
        ) : presets.data?.items.length ? (
          <ul className="preset-list">
            {presets.data.items.map((item) => (
              <li key={item.id}>
                <div>
                  <strong>{item.name}</strong>
                  <small>
                    {item.model_name} · {item.description || item.created_at}
                  </small>
                </div>
                <Button
                  disabled={disabled || load.isPending}
                  onClick={() => load.mutate(item.id)}
                >
                  加载
                </Button>
              </li>
            ))}
          </ul>
        ) : (
          <Empty description="暂无模板" image={Empty.PRESENTED_IMAGE_SIMPLE} />
        )}
        <Space>
          <Button
            disabled={offset === 0}
            onClick={() => setOffset((x) => Math.max(0, x - 20))}
          >
            上一页
          </Button>
          <Button
            disabled={!presets.data?.has_more}
            onClick={() => setOffset((x) => x + 20)}
          >
            下一页
          </Button>
        </Space>
        {[presets.error, save.error, load.error].filter(Boolean).map((e, i) => (
          <Alert key={i} type="error" title={e!.message} />
        ))}
      </Modal>
    </>
  );
}
