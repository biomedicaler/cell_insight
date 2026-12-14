import { useEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Alert, InputNumber, Select, Space } from "antd";
import * as echarts from "echarts/core";
import { LineChart } from "echarts/charts";
import {
  GridComponent,
  TooltipComponent,
  LegendComponent,
  DataZoomComponent,
} from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import { request } from "../api/client";
import { metricPage, type Metric } from "../api/workspace";
import { ApiFailure } from "./ApiFailure";
echarts.use([
  LineChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  DataZoomComponent,
  CanvasRenderer,
]);
export const METRIC_LIMIT = 5000;
export function mergeMetrics(before: Metric[], after: Metric[]) {
  const byId = new Map([...before, ...after].map((p) => [p.id, p]));
  return [...byId.values()].sort((a, b) => a.id - b.id).slice(-METRIC_LIMIT);
}
export function chartSeries(points: Metric[]) {
  const coordinates = [...new Set(points.map((p) => p.axis_value))].sort(
    (a, b) => a - b,
  );
  return [...new Set(points.map((p) => p.series_key))].map((key) => {
    const values = new Map(
      points.filter((p) => p.series_key === key).map((p) => [p.axis_value, p]),
    );
    return {
      name: key,
      type: "line" as const,
      connectNulls: false,
      showSymbol: points.length < 100,
      data: coordinates.map((x) => [
        x,
        values.get(x)?.value_status === "VALID" ? values.get(x)!.value : null,
      ]),
    };
  });
}
type MetricsBuffer = {
  points: Metric[];
  cursor: number;
  rawCount: number;
  hasMore: boolean;
};
export function MetricChart({
  token,
  runId,
}: {
  token: string;
  runId: string;
}) {
  const cache = useQueryClient(),
    [axis, setAxis] = useState("epoch"),
    [metricName, setMetricName] = useState("loss"),
    [from, setFrom] = useState<number | null>(null),
    [to, setTo] = useState<number | null>(null);
  const host = useRef<HTMLDivElement>(null);
  const chartRef = useRef<ReturnType<typeof echarts.init> | null>(null);
  const key = ["metrics", runId, axis, from, to];
  const metrics = useQuery<MetricsBuffer>({
    queryKey: key,
    queryFn: async () => {
      const previous = cache.getQueryData<MetricsBuffer>(key);
      const params = new URLSearchParams({
        axis,
        max_points: "1000",
        after_id: String(previous?.cursor ?? 0),
      });
      if (from !== null) params.set("from", String(from));
      if (to !== null) params.set("to", String(to));
      const data = await request(
        token,
        `/runs/${runId}/metrics?${params}`,
        metricPage,
      );
      return {
        points: mergeMetrics(previous?.points ?? [], data.points),
        cursor: data.next_cursor,
        rawCount: data.raw_count,
        hasMore: data.has_more,
      };
    },
    enabled: !!token,
    refetchInterval: (q) => (q.state.data?.hasMore ? 250 : 1500),
    gcTime: 60000,
  });
  useEffect(() => {
    if (!host.current) return;
    const chart = echarts.init(host.current);
    chartRef.current = chart;
    chart.setOption({
      animation: false,
      tooltip: { trigger: "axis", renderMode: "richText" },
      legend: { type: "scroll", top: 0 },
      grid: { top: 58, left: 65, right: 25, bottom: 70 },
      xAxis: { type: "value", minInterval: 1 },
      yAxis: { type: "value", scale: true },
      dataZoom: [{ type: "inside" }, { type: "slider" }],
      series: [],
    });
    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(host.current);
    return () => {
      observer.disconnect();
      chart.dispose();
      chartRef.current = null;
    };
  }, []);
  const names = [
    ...new Set((metrics.data?.points ?? []).map((point) => point.name)),
  ].sort();
  const activeName = names.includes(metricName) ? metricName : "";
  useEffect(() => {
    chartRef.current?.setOption(
      {
        xAxis: { name: axis },
        series: chartSeries(
          (metrics.data?.points ?? []).filter(
            (point) => !activeName || point.name === activeName,
          ),
        ),
      },
      { replaceMerge: ["series"] },
    );
  }, [metrics.data?.points, axis, activeName]);
  return (
    <section className="panel">
      <div className="panel-title">
        <h2>Metrics</h2>
        <Space wrap>
          <Select
            virtual={false}
            aria-label="指标坐标轴"
            value={axis}
            onChange={setAxis}
            options={["epoch", "optimizer_step", "summary"].map((value) => ({
              value,
              label: value,
            }))}
          />
          <Select
            virtual={false}
            aria-label="指标名称"
            value={activeName}
            onChange={setMetricName}
            options={[
              { value: "", label: "全部指标" },
              ...names.map((value) => ({ value, label: value })),
            ]}
          />
          <InputNumber
            aria-label="指标范围起点"
            placeholder="起点"
            min={0}
            value={from}
            onChange={setFrom}
          />
          <InputNumber
            aria-label="指标范围终点"
            placeholder="终点"
            min={0}
            value={to}
            onChange={setTo}
          />
        </Space>
      </div>
      <ApiFailure error={metrics.error} />
      <p className="muted">
        原始点 {metrics.data?.rawCount ?? 0} · 页面保留最近最多 {METRIC_LIMIT}{" "}
        点{metrics.data?.hasMore ? " · 正在补读历史" : ""}
        。缺失、UNAVAILABLE、NONFINITE 显示为空缺，不补零；epoch 与
        optimizer_step 分开。
      </p>
      {!metrics.data?.points.length && (
        <Alert
          type="info"
          title="该坐标轴尚无指标；没有验证集时不会生成 val 曲线。"
        />
      )}
      <div
        ref={host}
        className="metric-chart"
        role="img"
        aria-label={`${axis} 训练指标曲线`}
      />
    </section>
  );
}
