import { request, ApiError } from "./client";
import { operationCreation } from "./workspace";

export async function durableCreate(
  token: string,
  path: string,
  body: unknown,
  scope: string,
) {
  const storageKey = `cell-insight.creation.${scope}`;
  const saved = localStorage.getItem(storageKey);
  const operation = saved
    ? (JSON.parse(saved) as { key: string; path: string; body: unknown })
    : { key: crypto.randomUUID(), path, body };
  // Preserve the exact previous request after an ambiguous response, even across refresh.
  if (
    operation.path !== path ||
    JSON.stringify(operation.body) !== JSON.stringify(body)
  )
    throw new Error("存在待确认的创建请求，请使用之前的参数重试。");
  localStorage.setItem(storageKey, JSON.stringify(operation));
  let result;
  try {
    result = await request(token, path, operationCreation, operation.body, {
      "Idempotency-Key": operation.key,
    });
  } catch (error) {
    if (definitiveRejection(error)) localStorage.removeItem(storageKey);
    throw error;
  }
  localStorage.removeItem(storageKey);
  return result;
}
export function definitiveRejection(error: unknown) {
  return (
    error instanceof ApiError &&
    !!error.httpStatus &&
    [400, 401, 403, 404, 409, 422].includes(error.httpStatus) &&
    !error.code.includes("IDEMPOTENCY")
  );
}
export function pendingCreation(
  scope: string,
): { path: string; body: Record<string, unknown> } | null {
  const saved = localStorage.getItem(`cell-insight.creation.${scope}`);
  return saved ? JSON.parse(saved) : null;
}
