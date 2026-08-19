# IdentitySeed v1

Личный Seedream-подобный генератор для одного персонажа: iPhone принимает
пять фото лица, ПК генерирует варианты через ComfyUI, а затем сортирует их по
локальной похожести лица. Это честная первая версия **своего модельного
продукта**, а не заявление, что на домашнем ПК была обучена фундаментальная
модель масштаба Seedream.

```mermaid
flowchart LR
  phone["iPhone: 5 фото + промт"] --> api["IdentitySeed API на ПК"]
  api --> comfy["ComfyUI: multi-reference модель"]
  comfy --> rank["Локальный face-score и сортировка"]
  rank --> phone
```

## Что уже делает v1

- принимает строго пять видов одного лица: анфас, два ¾, два профиля;
- передаёт **все пять** референсов в один API-workflow ComfyUI;
- добавляет фиксированную инструкцию сохранения формы лица, расстояния глаз,
  носа, губ, челюсти, линии роста волос, возраста, естественной асимметрии и
  текстуры кожи;
- создаёт 2 или 4 кандидата последовательно, поэтому не пытается занять всю
  VRAM несколькими генерациями одновременно;
- сохраняет статус задания, показывает ход работы и умеет остановить его;
- при включённом InsightFace оценивает кандидаты **локально на ПК** по всем
  доступным референсам и показывает лучший первым;
- запускает отдельный `Flux2-dataset` workflow серией из 8, 16 или 24 кадров,
  сохраняет пять исходников, `targets/` и `captions.json` в формате для
  будущей face-LoRA;
- имеет универсальный режим от 1 до 10 референсов: можно сочетать лицо, тело,
  одежду, товар, упаковку, фон и логотип, задав роль каждому изображению;
- защищает API необязательным токеном, а референсы не раздаёт как открытые
  статические файлы.

## Важная граница

`IdentitySeed` сейчас — собственный five-reference identity engine поверх
открытой модели и твоего workflow. Полноценную базовую модель уровня Seedream
с нуля домашняя RTX 5060 Ti 16 GB не обучит: для этого нужен огромный
датасет и кластер GPU. Но этот проект уже создаёт нужное поведение по пяти
фото и даёт основу для дальнейшего собственного адаптера/LoRA.

## Что нужно на ПК

1. Windows PC с ComfyUI, запущенным на `http://127.0.0.1:8188`.
2. Обновлённый ComfyUI и три модели, которые уже видны у тебя в ComfyUI:
   `flux-2-klein-base-4b-fp8.safetensors`, `qwen_3_4b.safetensors`,
   `full_encoder_small_decoder.safetensors`.
   Для отдельного режима датасета нужен именно набор моделей из присланного
   workflow: `flux-2-klein-4b-fp8.safetensors`, `qwen_3_4b.safetensors` и
   `flux2-vae.safetensors`.
3. Python 3.11 или 3.12.

Не подставляй обычную single-image node вместо пяти референсов: приложение
специально не даст начать генерацию, пока все обязательные связи workflow не
настроены.

## Настройка ComfyUI один раз

1. Импортируй `backend/workflows/IdentitySeed_Flux2Klein4B_Light.json` в
   ComfyUI и проверь один кадр. В нём уже есть пять независимых `Load Image`:
   `front`, `three_quarter_left`, `three_quarter_right`, `left_profile`,
   `right_profile`.
2. Скопируй `IdentitySeed_Flux2Klein4B_Light_api.json` в
   `C:\\IdentitySeed\\workflow_api.json`.
3. Скопируй `identityseed.flux2-klein-light.bindings.json` в
   `C:\\IdentitySeed\\identityseed.bindings.json`.
4. Для датасета скопируй рекомендуемый лёгкий вариант
   `Flux2-dataset_light_api.json` в
   `C:\\IdentitySeed\\Flux2-dataset_light_api.json` и
   `identityseed.flux2-dataset.bindings.json` в
   `C:\\IdentitySeed\\identityseed.flux2-dataset.bindings.json`.
   Он сохраняет присланную тобой схему с пятью `ReferenceLatent`, но перед
   VAE уменьшает каждый референс до 0,35 МП. Оригинал без уменьшения лежит
   рядом как `Flux2-dataset_api.json`.
5. Для режима **Референсы** скопируй
   `IdentitySeed_Flux2Klein4B_Universal10Ref_Light_api.json` в
   `C:\\IdentitySeed\\IdentitySeed_Flux2Klein4B_Universal10Ref_Light_api.json`
   и `identityseed.flux2-klein-universal10ref.bindings.json` в
   `C:\\IdentitySeed\\identityseed.flux2-klein-universal10ref.bindings.json`.

Этот граф использует только штатные ноды ComfyUI: он масштабирует каждый
референс до 0.35 МП, собирает пять `ReferenceLatent`-условий и генерирует по
одному кадру в 20 шагов. Для другого графа можно по-прежнему использовать
`identityseed.bindings.example.json` и инструкцию связки.

## Запуск backend на Windows

В папке `backend` выполни:

```bat
copy .env.example .env
notepad .env
```

Заполни как минимум:

```env
COMFYUI_URL=http://127.0.0.1:8188
IDENTITY_WORKFLOW_PATH=C:/IdentitySeed/workflow_api.json
IDENTITY_BINDINGS_PATH=C:/IdentitySeed/identityseed.bindings.json
IDENTITY_DATASET_WORKFLOW_PATH=C:/IdentitySeed/Flux2-dataset_light_api.json
IDENTITY_DATASET_BINDINGS_PATH=C:/IdentitySeed/identityseed.flux2-dataset.bindings.json
IDENTITY_UNIVERSAL_WORKFLOW_PATH=C:/IdentitySeed/IdentitySeed_Flux2Klein4B_Universal10Ref_Light_api.json
IDENTITY_UNIVERSAL_BINDINGS_PATH=C:/IdentitySeed/identityseed.flux2-klein-universal10ref.bindings.json
IDENTITY_API_TOKEN=длинный-личный-токен
```

Потом запусти `start_identityseed_windows.bat`. Он создаст Python-окружение,
установит зависимости и откроет API на порту `8000`.

Проверь в браузере ПК:

```text
http://127.0.0.1:8000/identity/status
```

`ready: true` означает, что ComfyUI доступен и пять обязательных связей
workflow заполнены.

`dataset_ready: true` отдельно подтверждает, что подключён и готов твой
`Flux2-dataset` граф. Обычная генерация может работать, даже если этот
отдельный workflow ещё не настроен.

`universal_ready: true` означает, что готов режим с 1–10 произвольными
референсами.

## Локальный отбор по похожести лица — опционально

По умолчанию проект не делает вид, что знает, какой кадр похож лучше: он
оставляет генераторный порядок. Чтобы включить реальную локальную сортировку:

```bat
cd backend
.venv\Scripts\activate
pip install -r requirements-face.txt
```

В `backend/.env` поставь:

```env
IDENTITY_FACE_SCORER=insightface
IDENTITY_FACE_SCORER_CUDA=true
```

InsightFace получает эмбеддинги пяти референсов и каждого сгенерированного
кадра **на том же ПК**. Это только сигнал для сортировки изображений, не
биометрическая авторизация и не обещание стопроцентного совпадения.

## iPhone-клиент

В `mobile/.env` укажи LAN-адрес ПК и тот же токен:

```env
EXPO_PUBLIC_API_URL=http://192.168.1.100:8000
EXPO_PUBLIC_IDENTITY_TOKEN=длинный-личный-токен
```

После этого:

```bash
cd mobile
npm install
npx expo start --dev-client
```

Телефон и ПК должны быть доступны друг другу по LAN или твоей private-network.
Токен передаётся и при загрузке изображений результата, поэтому включённая
защита не ломает галерею iPhone.

## Сборка IPA для iPhone

В репозитории есть готовый GitHub Actions workflow
`.github/workflows/build-identityseed-ipa.yml`. Он собирает
`IdentitySeed-unsigned.ipa` на macOS без сертификата Apple.

1. Загрузите содержимое архива проекта в GitHub-репозиторий.
2. Откройте **Actions → Build IdentitySeed IPA → Run workflow**.
3. После завершения скачайте артефакт `IdentitySeed-unsigned-ipa`.
4. На Windows откройте полученный IPA в **Sideloadly** и подпишите его своим
   Apple ID — так приложение устанавливается на ваш iPhone.

IPA намеренно не подписан: сертификат и Apple ID остаются только у вас.

## Режим «Референсы» — лицо, товар, одежда и логотип

Выбери **Референсы** в iPhone-приложении и добавь от одного до десяти фото.
У каждого фото подпиши роль: например `лицо персонажа`, `одежда`, `сумка`,
`логотип бренда` или `фон`. В промте используй номера:

```text
Используй сумку из референса 1 и логотип из референса 2.
Сделай чистую квадратную карточку товара на светлом фоне.
```

Или для персонажа:

```text
Лицо из референса 1, тело и поза из референса 2, одежда из референса 3.
Фотореалистичный портрет в полный рост.
```

Backend подаёт в Flux.2 только активные ветки: если добавлены два изображения,
он не пытается загрузить остальные восемь. Для точного фирменного логотипа
генерация может приблизить мелкие буквы или знак; после удачной композиции
лучше наложить исходный прозрачный PNG в редакторе.

## Режим «Датасет LoRA»

В приложении выбери **Датасет LoRA**, загрузи те же пять ракурсов и начни с
`16 кадров`. Backend запускает присланный `Flux2-dataset` по одному кадру,
автоматически меняет ракурсы, свет и нейтральные сцены, а затем сохраняет на
ПК готовую структуру:

```text
backend/data/datasets/<dataset-id>/
  references/     # пять исходных фото
  targets/        # сгенерированные кадры
  captions.json   # подпись для каждого кадра
```

До обучения открой `targets/` и удали кадры с плохой похожестью, артефактами,
размытым лицом или изменённым возрастом. После этого можно собрать manifest:

```bash
cd backend
python ../training/build_identity_manifest.py --dataset data/datasets --output data/datasets/identityseed.jsonl
```

Это создаёт подготовленный набор для следующего шага — face-LoRA или
multi-reference adapter. Сам тренер намеренно не зашит в приложение: для
FLUX.2 нужно выбрать поддерживаемый и проверенный тренер отдельно.

## Настройки для твоей видеокарты 16 GB

- Начни с `768×1024`, `4` кандидатов и strength `0.92`.
- Кандидаты запускаются последовательно; это сохранит VRAM для модели.
- Если памяти не хватает, сначала выбери `2 кадра` или `768×1024` — не
  запускай второй backend параллельно.
- Пять фото — хороший формат для inference. Для отдельной LoRA одного
  персонажа позже лучше собрать 15–30 чистых разнообразных фото.

## Будущая собственная модель

Папка [`training`](training/README.md) содержит строгий формат датасета и
скрипт manifest для следующей фазы: multi-reference identity adapter / LoRA.
Он собирает записи вида «5 референсов → целевое изображение + промт» и
отбрасывает неполные личности. Так мы сможем дообучить свой адаптер на
открытой базе, когда выберем стабильный тренер для FLUX.2.

## Проверка кода

```bash
cd backend
.venv/bin/python -m unittest discover -s tests -v
```

На Windows замени `.venv/bin/python` на `.venv\Scripts\python.exe`.
