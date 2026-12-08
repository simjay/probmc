// API members used to live on the single-page guide. Preserve shared deep links.
const fragment = window.location.hash;
if (document.querySelector("main.guide") && fragment.startsWith("#probmc.")) {
  window.location.replace("api.html" + fragment);
}
