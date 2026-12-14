import { useState } from "react";
import { Button, Input, Modal, Tag } from "antd";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";
import { useUI } from "./ui";
import { queryClient } from "./providers";

export function AppShell() {
  const { token, setToken } = useUI();
  const [open, setOpen] = useState(false);
  const [entry, setEntry] = useState("");
  const location = useLocation();
  const navigation = [
    ["/overview", "概览"],
    ["/training/new", "训练配置"],
    ["/training/tasks", "训练任务"],
    ["/settings", "Settings"],
  ];
  const label = location.pathname.startsWith("/runs/")
    ? "执行结果"
    : (navigation.find(([path]) => location.pathname.startsWith(path))?.[1] ??
      "工作区");
  return (
    <div className="shell">
      <aside className="sidebar">
        <Link className="brand" to="/overview">
          <span className="brand-mark">◉</span>
          <span>
            Cell Insight<small>TRAINING WORKBENCH</small>
          </span>
        </Link>
        <div className="nav-caption">工作区</div>
        <nav className="workspace-nav" aria-label="工作区导航">
          {navigation.map(([path, title]) => (
            <NavLink key={path} to={path} className="nav-item">
              <span>{title}</span>
              <span className="nav-arrow">↗</span>
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <span className="local-dot" /> 本地工作区
          <small>单机 · 独立 Worker</small>
        </div>
      </aside>
      <div className="workspace">
        <header className="topbar">
          <span>
            工作区 <span className="slash">/</span> {label}
          </span>
          <div>
            <Tag variant="filled">{token ? "会话密钥已设置" : "等待连接"}</Tag>
            <Button size="small" onClick={() => setOpen(true)}>
              连接后端
            </Button>
          </div>
        </header>
        <Outlet />
      </div>
      <Modal
        title="连接本地后端"
        open={open}
        onCancel={() => {
          setOpen(false);
          setEntry("");
        }}
        onOk={() => {
          queryClient.clear();
          setToken(entry.trim());
          setEntry("");
          setOpen(false);
        }}
        okText="连接"
      >
        <p>
          粘贴后端终端显示的
          X-Workbench-Session。密钥仅保存在当前页面内存，刷新后需重新输入。
        </p>
        <Input.Password
          aria-label="会话密钥"
          autoComplete="off"
          value={entry}
          onChange={(e) => setEntry(e.target.value)}
        />
        <p className="muted">
          API 请求通过本地 Vite 代理转发，默认后端端口 8765。
        </p>
      </Modal>
    </div>
  );
}
