// Apply the chosen palette before the first paint. Only the theme preference persists.
try {
  if (localStorage.getItem("newsbench-theme") === "dark")
    document.documentElement.dataset.theme = "dark";
} catch {
  /* The light palette also works without browser storage. */
}
