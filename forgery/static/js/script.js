/* ================== script.js ================== */
function toggleDarkMode() {
  document.body.classList.toggle('dark');
  localStorage.setItem('theme', document.body.classList.contains('dark') ? 'dark' : 'light');
}

function switchTab(event, tabId) {
  event.preventDefault();
  document.querySelectorAll('.tab-btn, .sidebar a').forEach(el => el.classList.remove('active'));
  event.target.classList.add('active');

  document.querySelectorAll('.tab-content').forEach(tab => tab.classList.remove('active'));
  document.getElementById(tabId).classList.add('active');
}

function validateForm() {
  const original = document.getElementById("original_signature").files.length;
  const cheque = document.getElementById("cheque_signature").files.length;
  if (!original || !cheque) {
    alert("Please upload both signatures!");
    return false;
  }
  return true;
}

window.onload = () => {
  if (localStorage.getItem('theme') === 'dark') {
    document.body.classList.add('dark');
  }
};
