export const start: (width: number, height: number, ids: number[]) => boolean;
export const status: () => string;
export const requestFrame: () => boolean;
export const readFrame: () => ArrayBuffer;
export const stop: () => void;
