import { Alert } from "antd";
import { ApiError } from "../api/client";
export function ApiFailure({ error }: { error: Error | null | undefined }) {
  return error ? (
    <Alert
      type="error"
      title={error.message}
      description={
        error instanceof ApiError ? (
          <>
            <small>
              {error.code} · {error.requestId}
            </small>
            {error.details.map((d, i) => (
              <p key={i}>
                {d.path} {d.message}
              </p>
            ))}
          </>
        ) : undefined
      }
    />
  ) : null;
}
