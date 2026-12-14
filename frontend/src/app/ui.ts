import { create } from "zustand";

// Session credentials are memory-only. Never serialize this store.
export const useUI = create<{
  token: string;
  search: string;
  advanced: boolean;
  group: string;
  setToken: (token: string) => void;
  setSearch: (search: string) => void;
  setAdvanced: (advanced: boolean) => void;
  setGroup: (group: string) => void;
}>((set) => ({
  token: "",
  search: "",
  advanced: false,
  group: "general",
  setToken: (token) => set({ token }),
  setSearch: (search) => set({ search }),
  setAdvanced: (advanced) => set({ advanced }),
  setGroup: (group) => set({ group }),
}));
