import { Alert, Tag } from "antd";
import type { Diagnostic, Preparation } from "../../api/types";
export function Diagnostics({
  items,
  onLocate,
}: {
  items: Diagnostic[];
  onLocate?: (path: string) => void;
}) {
  return (
    <ul className="diagnostics">
      {items.map((d, i) => (
        <li key={i}>
          <strong>{d.code}</strong> {d.message}
          {d.path && (
            <button type="button" onClick={() => onLocate?.(d.path!)}>
              {d.path}
            </button>
          )}
        </li>
      ))}
    </ul>
  );
}
export function PreflightPanel({ value }: { value: Preparation }) {
  return (
    <div className="preflight-result">
      <Alert
        type={value.report.passed ? "success" : "error"}
        title={value.report.passed ? "静态与资源预检通过" : "预检未通过"}
      />
      {value.datasets && (
        <>
          <div className="stat-grid">
            <div>
              <strong>{value.datasets.unique_images}</strong>
              <span>唯一图像</span>
            </div>
            <div>
              <strong>
                {value.datasets.estimated_samples_per_epoch ?? "未知"}
              </strong>
              <span>预计每轮采样</span>
            </div>
          </div>
          <p className="muted">
            计数预估，未迭代数据集；不代表运行时 Smoke Test。
          </p>
          <details>
            <summary>Dataset Manifest / 版本指纹</summary>
            <pre>{JSON.stringify(value.datasets.manifests, null, 2)}</pre>
          </details>
        </>
      )}
      <Diagnostics items={value.report.errors} />
      {value.report.warnings.length > 0 && (
        <>
          <Tag color="gold">警告</Tag>
          <Diagnostics items={value.report.warnings} />
        </>
      )}
      {value.report.unverified.length > 0 && (
        <>
          <Tag>尚未验证</Tag>
          <Diagnostics items={value.report.unverified} />
        </>
      )}
      {value.report.wait_reasons.length > 0 && (
        <>
          <Tag color="blue">资源等待原因</Tag>
          <Diagnostics items={value.report.wait_reasons} />
        </>
      )}
      <details>
        <summary>资源与环境证据</summary>
        <pre>{JSON.stringify(value.environment, null, 2)}</pre>
      </details>
    </div>
  );
}
