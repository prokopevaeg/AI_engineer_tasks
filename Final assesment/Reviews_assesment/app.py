import os, json
import numpy as np
import pandas as pd
import joblib
from tensorflow import keras
from flask import Flask, request, render_template_string

HERE = os.path.dirname(os.path.abspath(__file__))
def p(name): return os.path.join(HERE, name)

app = Flask(__name__)

nn  = keras.models.load_model(p('nn_text.keras'))
tok = joblib.load(p('tokenizer.joblib'))
with open(p('tok_params.json')) as f: params = json.load(f)
VOCAB, MAXLEN = int(params['vocab']), int(params['maxlen'])

def tokenize(txt):
    return keras.preprocessing.sequence.pad_sequences(
        tok.texts_to_sequences([str(txt)]), maxlen=MAXLEN, padding='post', truncating='post')

# три коротких формулировки — для пользователя, без терминов
ROUTE = {
    'low':  'Отзыв помечен как жалоба. Обработать в первую очередь — ответить в течение дня.',
    'mid':  'Отзыв спорный. Передать на второй просмотр по тексту, не человеку сразу.',
    'high': 'Отзыв не жалоба. В обычном потоке, без срочности.',
}

HTML = '''
<!doctype html>
<title>Проверка отзыва — жалоба или нет</title>
<body style="font-family:sans-serif; max-width:720px; margin:32px auto; line-height:1.6; color:#222">
<h1>Проверить отзыв</h1>
<p>Вставьте текст отзыва — система определит, жалоба ли это и насколько срочно её нужно взять в работу.</p>

<form method="post" style="margin:24px 0">
<textarea name="text" rows="5" cols="72" placeholder="Текст отзыва…" id="review-text">{{ text }}</textarea><br><br>
<input type="submit" name="check" value="Проверить" style="font-size:15px; padding:8px 18px">
<input type="submit" name="clear" value="Очистить" style="font-size:15px; padding:8px 18px; margin-left:8px">
</form>

{% if result %}
<div style="border:1px solid #ddd; border-radius:8px; padding:16px 20px; margin:18px 0">
<p style="font-size:18px; margin:0 0 4px"><b>{{ result.tag }}</b></p>
<p style="margin:4px 0"><span style="color:#777">Срочность:</span> <b>{{ result.urgency }}</b></p>
<p style="margin:4px 0"><span style="color:#777">Что делать:</span> {{ result.action }}</p>
</div>
{% endif %}

<script>
document.addEventListener('DOMContentLoaded', function () {
  var form = document.querySelector('form');
  var ta   = document.getElementById('review-text');
  form.addEventListener('click', function (e) {
    if (e.target && e.target.name === 'clear') {
      e.preventDefault();          // не отправлять форму
      ta.value = '';               // очистить поле
      ta.focus();                  // курсор в поле — можно печатать сразу
    }
  });
});
</script>

{% if user_rows %}
<h2>Последние проверенные отзывы</h2>
<table border="1" cellpadding="8" style="border-collapse:collapse; width:100%">
<tr style="background:#f4f4f4"><th>#</th><th>Отзыв</th><th>Жалоба?</th><th>Уверенность</th></tr>
{% for i,t,pl in user_rows %}<tr>
<td>{{ i }}</td>
<td>{{ t }}</td>
<td style="color:{% if pl>=0.5 %}#b30000{% elif pl>=0.3 %}#b38800{% else %}#0a7a00{% endif %}; font-weight:bold">
{% if pl>=0.5 %}да — срочно{% elif pl>=0.3 %}возможно{% else %}нет{% endif %}</td>
<td>{{ "%.0f"|format(pl*100) }}%</td>
</tr>{% endfor %}</table>
<p style="color:#777; font-size:13px">Всего проверено: {{ n_user }}. Из них помечено «жалоба, срочно»: {{ n_low_user }}. Модель не переобучается — добавленные отзывы лишь пополняют список.</p>
{% endif %}

<h2 style="margin-top:32px">Как это работает</h2>
<p style="color:#555">Система читает текст отзыва и оценивает, похожа ли формулировка на жалобу. Она не выносит приговор, а подсказывает, с чего начать: взять в работу сразу, сначала перечитать, или оставить в обычном потоке. Цифры «уверенность» — насколько модель уверена, а не «процент правоты».</p>
</body>
'''

@app.route('/', methods=['GET','POST'])
def index():
    text = request.form.get('text', 'Заходили пообедать в будни — остались разочарованы. Официанта ждали больше 15 минут, меню принесли без приборов, а суп подали едва тёплым.') if request.method=='POST' else ''
    result = None
    if request.method=='POST':
        proba = nn.predict(tokenize(text), verbose=0)[0]
        p_low = float(proba[0])
        # одна простая шкала вместо трёх классов и трёх вероятностей
        if p_low >= 0.5:
            tag, urgency, action = 'Жалоба — срочно', 'высокая', ROUTE['low']
        elif p_low >= 0.3:
            tag, urgency, action = 'Возможно жалоба', 'средняя', ROUTE['mid']
        else:
            tag, urgency, action = 'Не жалоба', 'низкая', ROUTE['high']
        result = {'tag': tag, 'urgency': urgency, 'action': action,
                  'p_low': p_low}
        if not hasattr(app, '_user'): app._user = []
        app._user.append((len(app._user)+1, text, p_low))
    user_rows = getattr(app, '_user', [])
    return render_template_string(HTML, text=text, result=result,
        user_rows=user_rows, n_user=len(user_rows),
        n_low_user=sum(1 for _,_,pl in user_rows if pl>=0.5))

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8501)