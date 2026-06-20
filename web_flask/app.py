import os
import sys
import hashlib

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Flask
from flask import Flask, redirect, url_for, request, render_template, Response, jsonify, redirect, send_from_directory
from werkzeug.utils import secure_filename
from gevent.pywsgi import WSGIServer

# Some utilites
import numpy as np

from inference.gezixi.gezixi_inference import GeZiXiInfer
from utils.hparams import set_hparams, hparams
from utils.audio import save_wav
import random
import traceback
from zhon.hanzi import punctuation as zhp
import string

# Declare a flask app
app = Flask(__name__)
app.config['RESULTS_FOLDER'] = 'static/results/'
os.makedirs(os.path.join(os.path.dirname(__file__), 'static', 'results'), exist_ok=True)

# set hparams
set_hparams(config='configs/singing/fs2.yaml', exp_name='goat_run', print_hparams=False)
hparams['work_dir'] = 'H:\\FTGAN\\models\\model_ckpt_steps_400000.ckpt'
hparams['vocoder_ckpt'] = 'checkpoints/0109_hifigan_bigpopcs_hop128'
# 下面配置严格匹配 checkpoint 的实际训练参数
# 通过检查 state_dict 数据: 有 pitch_embed/pitch_predictor/dur_predictor, 无 energy_embed/pitchencoder/film
hparams['use_pitch_embed'] = True   # 有 pitch_embed.weight 和 pitch_predictor
hparams['use_energy_embed'] = False # 无 energy_embed
hparams['use_midi'] = False         # 无 pitchencoder/midi_embed/film 参数
hparams['use_spk_embed'] = True     # 有 spk_embed_proj.weight [256,256] (线性层)
hparams['use_spk_id'] = False       # 无 Embedding 层
hparams['pe_enable'] = False        # PE 检查点不存在
hparams['pitch_type'] = 'frame'     # 帧级别 pitch
hparams['pitch_norm'] = 'log'       # log 归一化 (f0 -> log2(f0))
hparams['use_uv'] = True
hparams['num_spk'] = 5
hparams['audio_sample_rate'] = 24000
hparams['hop_size'] = 128
hparams['fft_size'] = 512
hparams['win_size'] = 512
hparams['fmin'] = 10
hparams['fmax'] = 12000


# load model
model = GeZiXiInfer(hparams)
print('Model loaded.')

def extends_lyrics(input_dict):
    punc = string.punctuation + zhp
    lyrics = [i for i in input_dict['text'] if i != ' ']
    lyrics = [i if i not in punc else 'sp' for i in lyrics]
    if lyrics[0] != 'sp':
        lyrics.insert(0, 'sp')
    notes = [x.strip() for x in input_dict['notes'].split(' ') if x.strip() != '']
    while len(lyrics) < len(notes):
        idx = random.randint(2, len(lyrics) - 1)
        if lyrics[idx - 1] == 'sp':
            continue
        lyrics.insert(idx, '-')
    for idx, token in enumerate(lyrics):
        if token == 'sp':
            notes[idx] = 'sp'
    input_dict['text'] = ' '.join(lyrics)
    input_dict['notes'] = ' '.join(notes)

@app.route('/', methods=['GET'])
def index():
    # Main page
    return render_template('base.html')

@app.route('/p', methods=['GET'])
def p_index():
    # Main page
    return render_template('professional.html')

@app.route('/a', methods=['GET'])
def a_index():
    # Main page
    return render_template('amateur.html')


@app.route('/professional', methods=['GET', 'POST'])
def p_predict():
    if request.method == 'POST':
        # Make prediction
        try:
            req_data = request.json
            text_val = req_data.get('text', '')
            # Remove music accidentals, spaces, numbers, and punctuation to check if it contains only ASCII
            cleaned_text = text_val.replace('♯', '').replace('♭', '').replace(' ', '').replace('-', '')
            is_phoneme = all(ord(c) < 128 for c in cleaned_text) if cleaned_text else False
            
            if is_phoneme:
                req_data['input_type'] = 'phoneme'
            else:
                req_data['input_type'] = 'word'
                
            result = model.infer_once(req_data)
            print(f"Sung by {req_data['spk_name']}")
            item_label = req_data['spk_name'] + req_data['text'] + req_data['notes'] + req_data['notes_duration']
            item_name = str(hashlib.md5(item_label.encode("utf8")).hexdigest())
            wav_name = f'web_flask/static/results/{item_name}.wav'

            # Serialize the result, you can add additional fields
            save_wav(result, wav_name, hparams['audio_sample_rate'])

            return {'audioUrl': f'results/{item_name}.wav', 'status': True}
        except:
            traceback.print_exc()
            return {'audioUrl': None, 'status': False}

    return None

@app.route('/amateur', methods=['GET', 'POST'])
def a_predict():
    if request.method == 'POST':
        # Make prediction
        try:
            input_dict = request.json
            extends_lyrics(input_dict)
            result = model.infer_once(input_dict)
            print(f"Sung by {request.json['spk_name']}")
            item_label = request.json['spk_name'] + request.json['text'] + request.json['notes'] + request.json['notes_duration']
            item_name = str(hashlib.md5(item_label.encode("utf8")).hexdigest())
            wav_name = f'web_flask/static/results/{item_name}.wav'

            # Serialize the result, you can add additional fields
            save_wav(result, wav_name, hparams['audio_sample_rate'])

            return {'audioUrl': f'results/{item_name}.wav', 'status': True}
        except:
            traceback.print_exc()
            return {'audioUrl': None, 'status': False}

    return None

@app.route('/results/<filename>', methods=['GET'])
def download(filename):
    if request.method == "GET":
        path = os.path.isfile(os.path.join('web_flask', app.config['RESULTS_FOLDER'], filename));
        
        if path:
            return send_from_directory(app.config['RESULTS_FOLDER'], filename, as_attachment=True)
        else:
            print(f"{os.path.join('web_flask', app.config['RESULTS_FOLDER'], filename)} not found!")
    
    return None


if __name__ == '__main__':
    # app.run(port=5002, threaded=False)

    # Serve the app with gevent
    http_server = WSGIServer(('0.0.0.0', 5002), app)
    http_server.serve_forever()
