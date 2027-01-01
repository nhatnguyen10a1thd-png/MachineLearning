const get = id => document.getElementById(id);
const samples = document.querySelectorAll(".sample");
let current = 0;

const traitLabels = {
  upright: "Dựng", drooping: "Rủ", short: "Ngắn", long: "Dài",
  yes: "Có", no: "Không", unclear: "Chưa đủ chắc"
};

function showResults(result, label) {
  if (result.status === "rejected") {
    get("breed").textContent = "Chưa xác định";
    get("status").textContent = result.message;
    return;
  }
  get("breed").textContent = result.top[0].name;
  get("score-note").hidden = false;
  for (const item of result.top) {
    const row = document.createElement("div");
    row.className = "prediction";
    const score = (item.score * 100).toFixed(2).replace(".", ",") + "%";
    row.innerHTML = "<span></span><strong></strong><div><i></i></div>";
    row.querySelector("span").textContent = item.name;
    row.querySelector("strong").textContent = score;
    row.querySelector("i").style.width = item.score * 100 + "%";
    get("bars").append(row);
  }
  get("actual").hidden = !label;
  get("actual").textContent = "Nhãn thật  ·  " + label;
  get("actual").classList.toggle("error", label !== result.top[0].name);
  get("status").textContent = "Thời gian dự đoán  ·  " + result.milliseconds + " ms";
  for (const [trait, value] of Object.entries(result.attributes)) {
    get(trait).textContent = traitLabels[value];
  }
  if (get("white_patch_v3")) {
    get("white_patch_v3").textContent = traitLabels[result.white_patch_v3];
  }
  get("attributes").hidden = false;
}

async function analyze(file, sample) {
  const request = ++current;
  get("attributes").hidden = true;
  get("attributes").querySelectorAll("dd").forEach(cell => cell.textContent = "");
  get("actual").textContent = "";
  get("actual").hidden = true;
  get("bars").replaceChildren();
  get("score-note").hidden = true;
  get("breed").textContent = "Đang phân tích…";
  get("status").textContent = "";
  samples.forEach(button => button.setAttribute("aria-pressed", button === sample));
  try {
    if (sample) {
      const response = await fetch(sample.querySelector("img").src);
      file = await response.blob();
    }
    if (request !== current) return;
    if (file.size >= 12 * 1024 * 1024) throw new Error("Chọn ảnh nhỏ hơn 12 MB.");
    const photo = get("photo");
    URL.revokeObjectURL(photo.src);
    photo.src = URL.createObjectURL(file);
    const form = new FormData();
    form.append("image", file);
    const response = await fetch("/predict", { method: "POST", body: form });
    const result = await response.json();
    if (request !== current) return;
    if (!response.ok) throw new Error(result.error);
    showResults(result, sample?.dataset.name);
  } catch (error) {
    if (request !== current) return;
    get("breed").textContent = "Chưa đọc được ảnh";
    get("status").textContent = error.message;
  }
}

get("open").onclick = () => get("file").click();
get("file").onchange = event => {
  if (event.target.files.length) analyze(event.target.files[0]);
  event.target.value = "";
};
get("drop").ondragover = event => event.preventDefault();
get("drop").ondrop = event => {
  event.preventDefault();
  if (event.dataTransfer.files.length) analyze(event.dataTransfer.files[0]);
};
samples.forEach(button => button.onclick = () => analyze(null, button));
analyze(null, samples[0]);
