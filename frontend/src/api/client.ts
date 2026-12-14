import { z } from "zod";
import { diagnostic, type Diagnostic } from "./types";

export class ApiError extends Error {
  constructor(
    public code: string,
    message: string,
    public details: Diagnostic[] = [],
    public requestId?: string,
    public httpStatus?: number,
  ) {
    super(message);
  }
}
const errorContract = z.object({
  code: z.string(),
  message: z.string(),
  details: z.array(diagnostic).default([]),
  request_id: z.string().optional(),
});
export async function request<T>(
  token: string,
  path: string,
  contract: z.ZodType<T>,
  body?: unknown,
  headers?: Record<string, string>,
  options?: { method?: "GET" | "POST" | "PATCH"; signal?: AbortSignal },
): Promise<T> {
  if (!path.startsWith("/") || path.startsWith("//"))
    throw new Error("API path must be relative");
  let response: Response;
  try {
    response = await fetch(`/api/v1${path}`, {
      method: options?.method ?? (body === undefined ? "GET" : "POST"),
      signal: options?.signal,
      headers: {
        "X-Workbench-Session": token,
        ...(body === undefined ? {} : { "Content-Type": "application/json" }),
        ...headers,
      },
      body: body === undefined ? undefined : JSON.stringify(body),
      credentials: "omit",
      cache: "no-store",
      redirect: "error",
    });
  } catch {
    throw new ApiError(
      "NETWORK_ERROR",
      "无法连接本地后端；操作结果可能尚未确认，请保持当前草稿重试。",
    );
  }
  let data: unknown;
  try {
    data = await response.json();
  } catch {
    throw new ApiError(
      "INVALID_RESPONSE",
      "后端未返回 JSON，请检查服务与代理地址。",
    );
  }
  if (!response.ok) {
    const error = errorContract.safeParse(data);
    if (error.success)
      throw new ApiError(
        error.data.code,
        error.data.message,
        error.data.details,
        error.data.request_id,
        response.status,
      );
    throw new ApiError(
      "HTTP_ERROR",
      `请求失败（HTTP ${response.status}）`,
      [],
      undefined,
      response.status,
    );
  }
  const parsed = contract.safeParse(data);
  if (!parsed.success)
    throw new ApiError(
      "CONTRACT_MISMATCH",
      "后端响应与当前页面协议不兼容，请更新页面。",
    );
  return parsed.data;
}
