export const TZ = "Europe/Paris";
export const NUM = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });
export const ONE = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 1, minimumFractionDigits: 1 });
export const HOUR = new Intl.DateTimeFormat("en-GB", { timeZone: TZ, hour: "2-digit", minute: "2-digit" });
export const DAY = new Intl.DateTimeFormat("en-GB", { timeZone: TZ, weekday: "short", day: "numeric", month: "short" });
export const LONG_DAY = new Intl.DateTimeFormat("en-GB", { timeZone: TZ, weekday: "long", day: "numeric", month: "long" });
export const STAMP = new Intl.DateTimeFormat("en-GB", {
  timeZone: TZ, day: "numeric", month: "short", hour: "2-digit", minute: "2-digit",
});
export const ISO_DAY = new Intl.DateTimeFormat("en-CA", { timeZone: TZ });  // YYYY-MM-DD
export function mw(value) { return value == null ? "–" : `${NUM.format(value)} MW`; }
export function $(id) { return document.getElementById(id); }
