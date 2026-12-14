import { Alert, Button, Empty, Tabs } from "antd";
import { useMutation } from "@tanstack/react-query";
import { request } from "../../api/client";
import { diffContract, type ConfigurationInput } from "../../api/types";
export function ConfigurationDiff({
  token,
  before,
  after,
  onBaseline,
  disabled,
}: {
  token: string;
  before: ConfigurationInput;
  after: ConfigurationInput;
  onBaseline: () => void;
  disabled: boolean;
}) {
  const diff = useMutation({
    mutationFn: async () => ({
      authored: await request(token, "/configurations/diff", diffContract, {
        before,
        after,
        kind: "authored",
      }),
      resolved: await request(token, "/configurations/diff", diffContract, {
        before,
        after,
        kind: "resolved",
      }),
    }),
  });
  return (
    <div className="diff-panel">
      <div className="panel-actions">
        <span className="muted">与当前比较基线进行后端语义比较</span>
        <Button
          disabled={disabled}
          loading={diff.isPending}
          onClick={() => diff.mutate()}
        >
          计算两个 Diff
        </Button>
        <Button
          disabled={disabled}
          onClick={() => {
            onBaseline();
            diff.reset();
          }}
        >
          当前配置设为基线
        </Button>
      </div>
      {diff.error && <Alert type="error" title={diff.error.message} />}
      <Tabs
        items={(["authored", "resolved"] as const).map((kind) => ({
          key: kind,
          label:
            kind === "authored" ? "Authored · 显式配置" : "Resolved · 完整解析",
          children: diff.data ? (
            <>
              {!diff.data[kind].diff_available ? (
                <Alert
                  type="warning"
                  title="配置未通过解析，无法比较"
                  description={
                    <pre>
                      {JSON.stringify(
                        {
                          before: diff.data[kind].before,
                          after: diff.data[kind].after,
                        },
                        null,
                        2,
                      )}
                    </pre>
                  }
                />
              ) : (
                <>
                  <div className="table-scroll">
                    <table className="diff-table">
                      <thead>
                        <tr>
                          <th>字段</th>
                          <th>基线</th>
                          <th>当前配置</th>
                        </tr>
                      </thead>
                      <tbody>
                        {diff.data[kind].changes?.map((c, i) => (
                          <tr key={i}>
                            <td>
                              <code>{c.path}</code>
                              <small>
                                {c.operation}
                                {c.source_changed ? " · 来源变化" : ""}
                              </small>
                            </td>
                            <td>
                              <pre>
                                {c.before_present
                                  ? JSON.stringify(c.before, null, 2)
                                  : "未指定"}
                              </pre>
                            </td>
                            <td>
                              <pre>
                                {c.after_present
                                  ? JSON.stringify(c.after, null, 2)
                                  : "未指定"}
                              </pre>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  {!diff.data[kind].changes?.length && (
                    <Empty
                      description="配置值无差异"
                      image={Empty.PRESENTED_IMAGE_SIMPLE}
                    />
                  )}
                  <details>
                    <summary>环境 / Schema 上下文差异</summary>
                    <pre>
                      {JSON.stringify(diff.data[kind].context_changes, null, 2)}
                    </pre>
                  </details>
                </>
              )}
            </>
          ) : (
            <Empty
              description="解析后可计算差异"
              image={Empty.PRESENTED_IMAGE_SIMPLE}
            />
          ),
        }))}
      />
    </div>
  );
}
