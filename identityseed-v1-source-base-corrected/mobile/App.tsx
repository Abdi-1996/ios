import { useEffect, useMemo, useState } from "react";
import {
  ActivityIndicator,
  Alert,
  Image,
  Pressable,
  SafeAreaView,
  ScrollView,
  StatusBar,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";
import * as ImagePicker from "expo-image-picker";

import {
  GenerationJob,
  ReferenceAngle,
  ReferencePhoto,
  UniversalReferencePhoto,
  cancelIdentityGeneration,
  createIdentityProject,
  createUniversalReferenceSet,
  getIdentityGeneration,
  getIdentityStatus,
  isGenerationFinished,
  protectedImageSource,
  startIdentityDataset,
  startIdentityGeneration,
  startUniversalGeneration,
} from "./src/api";

const SLOTS: Array<{ angle: ReferenceAngle; title: string; caption: string }> = [
  { angle: "front", title: "Анфас", caption: "смотреть прямо" },
  { angle: "three_quarter_left", title: "¾ слева", caption: "левый поворот" },
  { angle: "three_quarter_right", title: "¾ справа", caption: "правый поворот" },
  { angle: "left_profile", title: "Профиль слева", caption: "левый профиль" },
  { angle: "right_profile", title: "Профиль справа", caption: "правый профиль" },
];

const ASPECTS = [
  { label: "Портрет", width: 768, height: 1024 },
  { label: "Квадрат", width: 1024, height: 1024 },
  { label: "Широкий", width: 1024, height: 768 },
] as const;

const CANDIDATE_COUNTS = [2, 4] as const;
const DATASET_COUNTS = [8, 16, 24] as const;
const UNIVERSAL_REFERENCE_LIMIT = 10;
const UNIVERSAL_ROLES = ["Главный объект", "Лицо персонажа", "Тело / поза", "Одежда", "Логотип", "Товар", "Упаковка", "Фон / стиль"];

type AppMode = "generation" | "dataset" | "universal";

function statusText(job: GenerationJob | null, mode: AppMode) {
  if (!job) {
    if (mode === "dataset") return "Готов создать датасет";
    if (mode === "universal") return "Готов к генерации по референсам";
    return "Готов к новой генерации";
  }
  if (job.status === "queued") return "В очереди на ПК…";
  const label = job.kind === "dataset" ? "Датасет" : job.kind === "universal" ? "Референсы" : "Генерация";
  if (job.status === "running") return `${label} ${job.completed_candidates + 1} из ${job.candidate_count}…`;
  if (job.status === "completed") return job.kind === "dataset" ? `Готово: сохранено ${job.candidates.length} кадров` : `Готово: ${job.candidates.length} вариантов`;
  if (job.status === "cancelled") return `${label} остановлен`;
  return job.error || `${label} не завершён`;
}

export default function App() {
  const [references, setReferences] = useState<ReferencePhoto[]>([]);
  const [universalReferences, setUniversalReferences] = useState<UniversalReferencePhoto[]>([]);
  const [name, setName] = useState("Новый персонаж");
  const [prompt, setPrompt] = useState("кинематографичный реалистичный портрет");
  const [mode, setMode] = useState<AppMode>("generation");
  const [requestedAngle, setRequestedAngle] = useState<ReferenceAngle>("front");
  const [identityStrength, setIdentityStrength] = useState(0.92);
  const [aspectIndex, setAspectIndex] = useState(0);
  const [candidateCount, setCandidateCount] = useState<(typeof CANDIDATE_COUNTS)[number]>(4);
  const [datasetCount, setDatasetCount] = useState<(typeof DATASET_COUNTS)[number]>(16);
  const [seed, setSeed] = useState(0);
  const [submitting, setSubmitting] = useState(false);
  const [serverReady, setServerReady] = useState<boolean | null>(null);
  const [datasetReady, setDatasetReady] = useState(false);
  const [datasetMessage, setDatasetMessage] = useState("");
  const [universalReady, setUniversalReady] = useState(false);
  const [universalMessage, setUniversalMessage] = useState("");
  const [serverMessage, setServerMessage] = useState("Проверка ПК…");
  const [activeJob, setActiveJob] = useState<GenerationJob | null>(null);

  const selectedAspect = ASPECTS[aspectIndex];
  const complete = references.length === SLOTS.length;
  const universalComplete = universalReferences.length > 0;
  const busy = submitting || (!!activeJob && !isGenerationFinished(activeJob.status));
  const activeModeReady = mode === "dataset" ? datasetReady : mode === "universal" ? universalReady : serverReady;
  const selectedReferencesComplete = mode === "universal" ? universalComplete : complete;
  const referenceMap = useMemo(
    () => new Map(references.map((reference) => [reference.angle, reference])),
    [references],
  );

  useEffect(() => {
    let alive = true;
    getIdentityStatus()
      .then((status) => {
        if (!alive) return;
        setServerReady(status.ready);
        setDatasetReady(Boolean(status.dataset_ready));
        setDatasetMessage(status.dataset_reason || "Датасет-workflow не настроен на ПК");
        setUniversalReady(Boolean(status.universal_ready));
        setUniversalMessage(status.universal_reason || "Workflow для произвольных референсов не настроен на ПК");
        if (status.ready) {
          const scorer = status.face_scorer === "insightface" ? "Локальная проверка лица включена" : "Порядок без face-score";
          setServerMessage(`ПК готов · ${scorer}`);
        } else {
          setServerMessage(status.reason || "Настрой IdentitySeed на ПК");
        }
      })
      .catch((error: Error) => {
        if (!alive) return;
        setServerReady(false);
        setServerMessage(error.message);
      });
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    if (!activeJob || isGenerationFinished(activeJob.status)) return;
    let cancelled = false;
    const poll = async () => {
      while (!cancelled) {
        await new Promise((resolve) => setTimeout(resolve, 1200));
        if (cancelled) return;
        try {
          const next = await getIdentityGeneration(activeJob.id);
          if (cancelled) return;
          setActiveJob(next);
          if (isGenerationFinished(next.status)) return;
        } catch (error) {
          if (!cancelled) {
            setServerMessage(error instanceof Error ? error.message : "Не удалось проверить генерацию");
          }
          return;
        }
      }
    };
    void poll();
    return () => {
      cancelled = true;
    };
  }, [activeJob?.id, activeJob?.status]);

  async function selectReference(angle: ReferenceAngle) {
    if (busy) return;
    const permission = await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (!permission.granted) {
      Alert.alert("Нет доступа", "Разреши доступ к Фото, чтобы выбрать референс.");
      return;
    }
    const result = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ["images"],
      quality: 1,
      allowsEditing: false,
      selectionLimit: 1,
      preferredAssetRepresentationMode: ImagePicker.UIImagePickerPreferredAssetRepresentationMode.Compatible,
    });
    if (result.canceled || !result.assets[0]) return;
    const asset = result.assets[0];
    const next: ReferencePhoto = {
      angle,
      uri: asset.uri,
      fileName: asset.fileName,
      mimeType: asset.mimeType,
    };
    setReferences((current) => [...current.filter((item) => item.angle !== angle), next]);
  }

  function removeReference(angle: ReferenceAngle) {
    if (busy) return;
    setReferences((current) => current.filter((reference) => reference.angle !== angle));
  }

  async function addUniversalReference() {
    if (busy || universalReferences.length >= UNIVERSAL_REFERENCE_LIMIT) return;
    const permission = await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (!permission.granted) {
      Alert.alert("Нет доступа", "Разреши доступ к Фото, чтобы выбрать референс.");
      return;
    }
    const result = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ["images"],
      quality: 1,
      allowsEditing: false,
      selectionLimit: 1,
      preferredAssetRepresentationMode: ImagePicker.UIImagePickerPreferredAssetRepresentationMode.Compatible,
    });
    if (result.canceled || !result.assets[0]) return;
    const asset = result.assets[0];
    setUniversalReferences((current) => [
      ...current,
      {
        uri: asset.uri,
        fileName: asset.fileName,
        mimeType: asset.mimeType,
        label: UNIVERSAL_ROLES[Math.min(current.length, UNIVERSAL_ROLES.length - 1)],
      },
    ]);
  }

  function updateUniversalRole(index: number, label: string) {
    if (busy) return;
    setUniversalReferences((current) => current.map((reference, currentIndex) => currentIndex === index ? { ...reference, label } : reference));
  }

  function removeUniversalReference(index: number) {
    if (busy) return;
    setUniversalReferences((current) => current.filter((_reference, currentIndex) => currentIndex !== index));
  }

  async function generate() {
    const hasRequiredReferences = mode === "universal" ? universalComplete : complete;
    if (!hasRequiredReferences) {
      Alert.alert(
        mode === "universal" ? "Нужен хотя бы один референс" : "Нужно пять фото",
        mode === "universal" ? "Добавь лицо, тело, одежду, товар, логотип или другой исходник." : "Добавь все пять углов лица перед генерацией.",
      );
      return;
    }
    if (!activeModeReady) {
      Alert.alert(
        "ПК ещё не готов",
        mode === "dataset" ? datasetMessage : mode === "universal" ? universalMessage : serverMessage,
      );
      return;
    }
    setSubmitting(true);
    try {
      const orderedReferences = SLOTS.map((slot) => referenceMap.get(slot.angle)!).filter(Boolean);
      const job = mode === "universal"
        ? await startUniversalGeneration({
            referenceSetId: (await createUniversalReferenceSet(name, universalReferences)).id,
            prompt,
            width: selectedAspect.width,
            height: selectedAspect.height,
            seed,
            candidateCount,
          })
        : mode === "dataset"
        ? await startIdentityDataset({
            projectId: (await createIdentityProject(name, orderedReferences)).id,
            prompt,
            identityStrength: Math.max(identityStrength, 0.98),
            width: selectedAspect.width,
            height: selectedAspect.height,
            seed,
            imageCount: datasetCount,
          })
        : await startIdentityGeneration({
            projectId: (await createIdentityProject(name, orderedReferences)).id,
            prompt,
            requestedAngle,
            identityStrength,
            width: selectedAspect.width,
            height: selectedAspect.height,
            seed,
            candidateCount,
          });
      setActiveJob(job);
      setSeed(job.seeds[job.seeds.length - 1] + 104729);
    } catch (error) {
      Alert.alert(mode === "dataset" ? "Не удалось создать датасет" : mode === "universal" ? "Не удалось запустить по референсам" : "Не удалось запустить", error instanceof Error ? error.message : "Неизвестная ошибка");
    } finally {
      setSubmitting(false);
    }
  }

  async function stopGeneration() {
    if (!activeJob || isGenerationFinished(activeJob.status)) return;
    try {
      setActiveJob(await cancelIdentityGeneration(activeJob.id));
    } catch (error) {
      Alert.alert("Не удалось остановить", error instanceof Error ? error.message : "Неизвестная ошибка");
    }
  }

  return (
    <SafeAreaView style={styles.safeArea}>
      <StatusBar barStyle="light-content" />
      <ScrollView contentContainerStyle={styles.container} showsVerticalScrollIndicator={false}>
        <View style={styles.header}>
          <View>
            <Text style={styles.eyebrow}>MULTI-REFERENCE IDENTITY ENGINE</Text>
            <Text style={styles.title}>IdentitySeed</Text>
          </View>
          <View style={[styles.status, activeModeReady ? styles.statusReady : styles.statusOffline]}>
            <View style={[styles.statusDot, activeModeReady ? styles.dotReady : styles.dotOffline]} />
            <Text style={styles.statusText}>{activeModeReady ? "ПК готов" : "Проверка"}</Text>
          </View>
        </View>

        <View style={styles.notice}>
          <Text style={styles.noticeTitle}>Один персонаж · пять ракурсов</Text>
          <Text style={styles.noticeText}>{serverMessage}</Text>
        </View>

        <View style={styles.modeRow}>
          <Pressable
            disabled={busy}
            onPress={() => setMode("generation")}
            style={[styles.modeButton, mode === "generation" && styles.modeButtonSelected, busy && styles.dimmed]}
          >
            <Text style={[styles.modeTitle, mode === "generation" && styles.modeTitleSelected]}>Кадр</Text>
            <Text style={[styles.modeCopy, mode === "generation" && styles.modeCopySelected]}>Один результат</Text>
          </Pressable>
          <Pressable
            disabled={busy}
            onPress={() => setMode("dataset")}
            style={[styles.modeButton, mode === "dataset" && styles.modeButtonSelected, busy && styles.dimmed]}
          >
            <Text style={[styles.modeTitle, mode === "dataset" && styles.modeTitleSelected]}>Датасет LoRA</Text>
            <Text style={[styles.modeCopy, mode === "dataset" && styles.modeCopySelected]}>Серия разных кадров</Text>
          </Pressable>
          <Pressable
            disabled={busy}
            onPress={() => setMode("universal")}
            style={[styles.modeButton, mode === "universal" && styles.modeButtonSelected, busy && styles.dimmed]}
          >
            <Text style={[styles.modeTitle, mode === "universal" && styles.modeTitleSelected]}>Референсы</Text>
            <Text style={[styles.modeCopy, mode === "universal" && styles.modeCopySelected]}>Лицо, товар, одежда, лого</Text>
          </Pressable>
        </View>

        {mode === "dataset" ? (
          <View style={[styles.datasetNotice, datasetReady ? styles.datasetNoticeReady : styles.datasetNoticeOffline]}>
            <Text style={styles.datasetNoticeTitle}>{datasetReady ? "Режим подготовки LoRA" : "Датасет-workflow пока не готов"}</Text>
            <Text style={styles.datasetNoticeText}>
              {datasetReady
                ? "Сохранит пять референсов, каждый готовый кадр и captions.json на ПК. Перед обучением оставь только удачные изображения."
                : datasetMessage}
            </Text>
          </View>
        ) : null}

        {mode === "universal" ? (
          <View style={[styles.datasetNotice, universalReady ? styles.datasetNoticeReady : styles.datasetNoticeOffline]}>
            <Text style={styles.datasetNoticeTitle}>{universalReady ? "До 10 произвольных референсов" : "Universal-workflow пока не готов"}</Text>
            <Text style={styles.datasetNoticeText}>
              {universalReady
                ? "Подпиши роль каждого изображения и упомяни его номер в промте. Например: «Сумка из референса 1, логотип из референса 2, карточка товара»."
                : universalMessage}
            </Text>
          </View>
        ) : null}

        {mode === "universal" ? (
          <>
            <Text style={styles.sectionTitle}>Референсы · {universalReferences.length}/{UNIVERSAL_REFERENCE_LIMIT}</Text>
            <Text style={styles.sectionHint}>Добавляй только нужные изображения. Роль объясняет модели, что именно взять: лицо, тело, одежду, товар или логотип.</Text>
            <View style={styles.universalGrid}>
              {universalReferences.map((reference, index) => (
                <View key={`${reference.uri}-${index}`} style={styles.universalCard}>
                  <Image source={{ uri: reference.uri }} style={styles.universalImage} />
                  <View style={styles.universalNumber}><Text style={styles.universalNumberText}>#{index + 1}</Text></View>
                  <Pressable disabled={busy} onPress={() => removeUniversalReference(index)} style={styles.removeButton} hitSlop={10}>
                    <Text style={styles.removeText}>×</Text>
                  </Pressable>
                  <TextInput
                    editable={!busy}
                    value={reference.label}
                    onChangeText={(value) => updateUniversalRole(index, value)}
                    style={styles.universalRoleInput}
                    placeholder="Роль этого референса"
                    placeholderTextColor="#6d7485"
                  />
                </View>
              ))}
              {universalReferences.length < UNIVERSAL_REFERENCE_LIMIT ? (
                <Pressable disabled={busy} onPress={addUniversalReference} style={[styles.universalAddCard, busy && styles.dimmed]}>
                  <Text style={styles.plus}>＋</Text>
                  <Text style={styles.universalAddTitle}>Добавить референс</Text>
                  <Text style={styles.universalAddText}>#{universalReferences.length + 1}</Text>
                </Pressable>
              ) : null}
            </View>
          </>
        ) : (
          <>
            <Text style={styles.sectionTitle}>Референсы лица</Text>
            <Text style={styles.sectionHint}>Одно лицо без фильтров и очков. Чем чище ракурсы, тем стабильнее результат.</Text>
            <View style={styles.referenceGrid}>
              {SLOTS.map((slot) => {
                const photo = referenceMap.get(slot.angle);
                return (
                  <Pressable
                    key={slot.angle}
                    disabled={busy}
                    onPress={() => selectReference(slot.angle)}
                    style={[styles.slot, photo && styles.slotFilled, busy && styles.dimmed]}
                  >
                    {photo ? <Image source={{ uri: photo.uri }} style={styles.referenceImage} /> : <Text style={styles.plus}>＋</Text>}
                    <View style={styles.slotLabel}>
                      <Text style={styles.slotTitle}>{slot.title}</Text>
                      <Text style={styles.slotCaption}>{slot.caption}</Text>
                    </View>
                    {photo ? (
                      <Pressable
                        disabled={busy}
                        onPress={(event) => {
                          event.stopPropagation();
                          removeReference(slot.angle);
                        }}
                        style={styles.removeButton}
                        hitSlop={10}
                      >
                        <Text style={styles.removeText}>×</Text>
                      </Pressable>
                    ) : null}
                  </Pressable>
                );
              })}
            </View>
          </>
        )}

        <Text style={styles.sectionTitle}>{mode === "universal" ? "Проект" : "Персонаж"}</Text>
        <TextInput
          editable={!busy}
          value={name}
          onChangeText={setName}
          style={styles.input}
          placeholder={mode === "universal" ? "Например: карточка сумки" : "Имя персонажа"}
          placeholderTextColor="#6d7485"
        />

        <Text style={styles.sectionTitle}>{mode === "dataset" ? "База для серии" : mode === "universal" ? "Что создать из референсов" : "Что сгенерировать"}</Text>
        <TextInput
          editable={!busy}
          value={prompt}
          onChangeText={setPrompt}
          style={[styles.input, styles.prompt]}
          multiline
          placeholder={mode === "dataset" ? "Например: натуральный фотореалистичный портрет, повседневный стиль" : mode === "universal" ? "Например: используй сумку из референса 1 и логотип из референса 2, сделай рекламную карточку товара" : "Опиши сцену, одежду, освещение и стиль…"}
          placeholderTextColor="#6d7485"
        />

        {mode === "generation" ? (
          <>
            <Text style={styles.sectionTitle}>Ракурс результата</Text>
            <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.chips}>
              {SLOTS.map((slot) => (
                <Pressable
                  key={slot.angle}
                  disabled={busy}
                  onPress={() => setRequestedAngle(slot.angle)}
                  style={[styles.chip, requestedAngle === slot.angle && styles.chipSelected, busy && styles.dimmed]}
                >
                  <Text style={[styles.chipText, requestedAngle === slot.angle && styles.chipTextSelected]}>{slot.title}</Text>
                </Pressable>
              ))}
            </ScrollView>

            <View style={styles.settingRow}>
              <View style={styles.settingCopy}>
                <Text style={styles.sectionTitle}>Сходство лица</Text>
                <Text style={styles.sectionHint}>0.92 — хороший старт. Повышай постепенно, если лицо «уходит».</Text>
              </View>
              <View style={styles.stepper}>
                <Pressable disabled={busy} onPress={() => setIdentityStrength((value) => Math.max(0.1, +(value - 0.02).toFixed(2)))} style={styles.stepperButton}>
                  <Text style={styles.stepperText}>−</Text>
                </Pressable>
                <Text style={styles.stepperValue}>{identityStrength.toFixed(2)}</Text>
                <Pressable disabled={busy} onPress={() => setIdentityStrength((value) => Math.min(1.5, +(value + 0.02).toFixed(2)))} style={styles.stepperButton}>
                  <Text style={styles.stepperText}>＋</Text>
                </Pressable>
              </View>
            </View>
          </>
        ) : mode === "dataset" ? (
          <View style={styles.datasetPlan}>
            <Text style={styles.datasetPlanTitle}>Автоматическое разнообразие</Text>
            <Text style={styles.datasetPlanText}>Приложение чередует анфас, ¾ и профили, а также студийный, дневной и тёплый свет. Так набор не будет состоять из одинаковых кадров.</Text>
          </View>
        ) : (
          <View style={styles.datasetPlan}>
            <Text style={styles.datasetPlanTitle}>Как связать разные фото</Text>
            <Text style={styles.datasetPlanText}>Дай каждому фото роль и напиши в промте его номер. Можно сочетать: лицо из #1, тело или позу из #2, одежду из #3, товар или логотип из #4.</Text>
          </View>
        )}

        <Text style={styles.sectionTitle}>{mode === "dataset" ? "Формат кадров" : mode === "universal" ? "Формат результата" : "Формат"}</Text>
        <View style={styles.aspectRow}>
          {ASPECTS.map((aspect, index) => (
            <Pressable
              key={aspect.label}
              disabled={busy}
              onPress={() => setAspectIndex(index)}
              style={[styles.aspect, index === aspectIndex && styles.aspectSelected, busy && styles.dimmed]}
            >
              <Text style={[styles.aspectText, index === aspectIndex && styles.aspectTextSelected]}>{aspect.label}</Text>
            </Pressable>
          ))}
        </View>

        <Text style={styles.sectionTitle}>{mode === "dataset" ? "Размер набора" : "Варианты"}</Text>
        <View style={styles.aspectRow}>
          {(mode === "dataset" ? DATASET_COUNTS : CANDIDATE_COUNTS).map((count) => (
            <Pressable
              key={count}
              disabled={busy}
              onPress={() => mode === "dataset" ? setDatasetCount(count as (typeof DATASET_COUNTS)[number]) : setCandidateCount(count as (typeof CANDIDATE_COUNTS)[number])}
              style={[styles.aspect, count === (mode === "dataset" ? datasetCount : candidateCount) && styles.aspectSelected, busy && styles.dimmed]}
            >
              <Text style={[styles.aspectText, count === (mode === "dataset" ? datasetCount : candidateCount) && styles.aspectTextSelected]}>{count} кадра</Text>
            </Pressable>
          ))}
        </View>
        <Text style={styles.sectionHint}>{mode === "dataset" ? "16 кадров — хороший первый набор. После проверки оставь только резкие и похожие изображения." : mode === "universal" ? "Начни с 2 вариантов. Для точного фирменного логотипа лучше добавить его как прозрачный PNG уже после генерации." : "Они идут по одному, поэтому ПК не пытается держать несколько моделей одновременно."}</Text>

        {busy ? (
          <Pressable onPress={stopGeneration} style={styles.cancelButton}>
            <Text style={styles.cancelText}>Остановить генерацию</Text>
          </Pressable>
        ) : (
          <Pressable disabled={!selectedReferencesComplete || submitting || !activeModeReady} onPress={generate} style={[styles.generateButton, (!selectedReferencesComplete || submitting || !activeModeReady) && styles.generateDisabled]}>
            {submitting ? <ActivityIndicator color="#07101f" /> : <Text style={styles.generateText}>{selectedReferencesComplete ? mode === "dataset" ? `Создать датасет · ${datasetCount} кадров` : mode === "universal" ? `Сгенерировать по ${universalReferences.length} референсам` : "Сгенерировать с IdentitySeed" : mode === "universal" ? "Добавь хотя бы один референс" : `Добавь ещё ${5 - references.length} фото`}</Text>}
          </Pressable>
        )}

        <View style={styles.jobStatus}>
          {busy ? <ActivityIndicator color="#9db1ff" size="small" /> : null}
          <Text style={styles.jobStatusText}>{statusText(activeJob, mode)}</Text>
        </View>

        {activeJob?.face_scorer_detail ? (
          <View style={styles.scoreNote}>
            <Text style={styles.scoreNoteText}>{activeJob.face_scorer_detail}</Text>
          </View>
        ) : null}

        {activeJob?.candidates.length ? (
          <View style={styles.results}>
            <Text style={styles.sectionTitle}>{activeJob.kind === "dataset" ? "Кадры датасета" : activeJob.kind === "universal" ? "Результаты по референсам" : "Лучшие варианты"}</Text>
            <Text style={styles.sectionHint}>{activeJob.kind === "dataset" ? "Кадры уже сохранены на ПК в targets вместе с captions.json. Перед обучением удали неудачные вручную." : activeJob.kind === "universal" ? "Модель использовала активные референсы в том порядке и с теми ролями, которые ты указал." : "Первым показан кадр с наивысшим локальным score, если проверка включена."}</Text>
            <View style={styles.resultGrid}>
              {activeJob.candidates.map((candidate) => (
                <View key={candidate.id} style={styles.resultCard}>
                  <Image source={protectedImageSource(candidate.image_url)} style={styles.resultImage} />
                  <View style={styles.resultMeta}>
                    <Text style={styles.resultRank}>{activeJob.kind === "dataset" ? candidate.dataset_filename || "кадр" : `#${candidate.rank || "—"}`}</Text>
                    <Text style={styles.resultScore}>
                      {activeJob.kind === "dataset" ? "сохранён" : activeJob.kind === "universal" ? "по референсам" : candidate.similarity_score === null ? "без score" : `сходство ${(candidate.similarity_score * 100).toFixed(1)}%`}
                    </Text>
                  </View>
                  <Text style={styles.seedText}>seed {candidate.seed}</Text>
                  {activeJob.kind === "dataset" && candidate.caption ? <Text style={styles.resultCaption} numberOfLines={2}>{candidate.caption}</Text> : null}
                </View>
              ))}
            </View>
          </View>
        ) : null}
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeArea: { flex: 1, backgroundColor: "#070b14" },
  container: { padding: 20, paddingBottom: 48, gap: 14 },
  header: { flexDirection: "row", justifyContent: "space-between", alignItems: "center", marginTop: 4 },
  eyebrow: { color: "#7b8eaf", fontWeight: "800", fontSize: 10, letterSpacing: 1.1 },
  title: { color: "#f4f7ff", fontSize: 30, fontWeight: "800", marginTop: 2 },
  status: { flexDirection: "row", alignItems: "center", gap: 6, paddingHorizontal: 10, paddingVertical: 7, borderRadius: 999 },
  statusReady: { backgroundColor: "#0d342d" },
  statusOffline: { backgroundColor: "#2a2024" },
  statusDot: { width: 7, height: 7, borderRadius: 5 },
  dotReady: { backgroundColor: "#6be9bd" },
  dotOffline: { backgroundColor: "#ff9d9d" },
  statusText: { color: "#e7ecf7", fontWeight: "700", fontSize: 12 },
  notice: { backgroundColor: "#111a2d", borderWidth: 1, borderColor: "#203153", borderRadius: 18, padding: 15, gap: 4 },
  noticeTitle: { color: "#dce9ff", fontWeight: "800", fontSize: 15 },
  noticeText: { color: "#9aabca", fontSize: 13, lineHeight: 18 },
  modeRow: { flexDirection: "row", flexWrap: "wrap", gap: 9 },
  modeButton: { flexBasis: "47%", flexGrow: 1, minHeight: 72, padding: 13, borderRadius: 16, backgroundColor: "#0e1626", borderWidth: 1, borderColor: "#263652", justifyContent: "center", gap: 3 },
  modeButtonSelected: { backgroundColor: "#293f89", borderColor: "#8fa7ff" },
  modeTitle: { color: "#d6e0f8", fontWeight: "900", fontSize: 14 },
  modeTitleSelected: { color: "#fff" },
  modeCopy: { color: "#8190ac", fontSize: 10, fontWeight: "700" },
  modeCopySelected: { color: "#dce6ff" },
  datasetNotice: { borderRadius: 14, borderWidth: 1, padding: 12, gap: 4 },
  datasetNoticeReady: { backgroundColor: "#10271f", borderColor: "#28654d" },
  datasetNoticeOffline: { backgroundColor: "#2a2024", borderColor: "#663842" },
  datasetNoticeTitle: { color: "#e2edff", fontWeight: "900", fontSize: 13 },
  datasetNoticeText: { color: "#aab8d2", fontSize: 11, lineHeight: 16 },
  datasetPlan: { backgroundColor: "#0d1424", borderRadius: 14, borderWidth: 1, borderColor: "#203153", padding: 12, gap: 4 },
  datasetPlanTitle: { color: "#cbd9ff", fontWeight: "900", fontSize: 13 },
  datasetPlanText: { color: "#8ea0c1", fontSize: 11, lineHeight: 16 },
  sectionTitle: { color: "#eaf0ff", fontSize: 16, fontWeight: "800", marginTop: 8 },
  sectionHint: { color: "#8694af", fontSize: 12, lineHeight: 17, marginTop: -6 },
  referenceGrid: { flexDirection: "row", flexWrap: "wrap", gap: 10 },
  slot: { width: "31%", minHeight: 145, backgroundColor: "#0e1626", borderRadius: 16, borderWidth: 1, borderStyle: "dashed", borderColor: "#31425f", overflow: "hidden", justifyContent: "center", alignItems: "center" },
  slotFilled: { borderStyle: "solid", borderColor: "#6b8dff" },
  referenceImage: { ...StyleSheet.absoluteFillObject, width: undefined, height: undefined, resizeMode: "cover", opacity: 0.83 },
  plus: { color: "#aebce0", fontSize: 30, fontWeight: "300" },
  slotLabel: { position: "absolute", left: 0, right: 0, bottom: 0, backgroundColor: "rgba(5, 10, 20, 0.78)", padding: 8 },
  slotTitle: { color: "#f5f7ff", fontSize: 11, fontWeight: "800" },
  slotCaption: { color: "#aeb9ce", fontSize: 9, marginTop: 2 },
  removeButton: { position: "absolute", top: 7, right: 7, width: 24, height: 24, borderRadius: 12, backgroundColor: "rgba(5, 10, 20, 0.78)", alignItems: "center", justifyContent: "center" },
  removeText: { color: "#fff", fontSize: 20, lineHeight: 22 },
  universalGrid: { flexDirection: "row", flexWrap: "wrap", gap: 10 },
  universalCard: { width: "48%", minHeight: 190, backgroundColor: "#0e1626", borderRadius: 16, overflow: "hidden", borderWidth: 1, borderColor: "#31425f" },
  universalImage: { width: "100%", height: 124, backgroundColor: "#111a2b" },
  universalNumber: { position: "absolute", top: 7, left: 7, minWidth: 26, paddingHorizontal: 7, height: 24, borderRadius: 12, justifyContent: "center", alignItems: "center", backgroundColor: "rgba(5, 10, 20, 0.78)" },
  universalNumberText: { color: "#e6edff", fontSize: 11, fontWeight: "900" },
  universalRoleInput: { color: "#f5f7ff", backgroundColor: "#111a2b", borderColor: "#263652", borderWidth: 1, borderRadius: 10, margin: 8, paddingHorizontal: 9, paddingVertical: 7, fontSize: 11 },
  universalAddCard: { width: "48%", minHeight: 190, backgroundColor: "#0e1626", borderRadius: 16, borderWidth: 1, borderStyle: "dashed", borderColor: "#405880", justifyContent: "center", alignItems: "center", padding: 14, gap: 3 },
  universalAddTitle: { color: "#d7e1fa", fontWeight: "800", fontSize: 12, textAlign: "center" },
  universalAddText: { color: "#8494b1", fontWeight: "700", fontSize: 10 },
  input: { color: "#f5f7ff", backgroundColor: "#0e1626", borderColor: "#263652", borderWidth: 1, borderRadius: 14, paddingHorizontal: 14, paddingVertical: 13, fontSize: 15 },
  prompt: { minHeight: 108, textAlignVertical: "top" },
  chips: { gap: 8, paddingVertical: 2 },
  chip: { paddingVertical: 9, paddingHorizontal: 12, borderRadius: 999, backgroundColor: "#111a2b", borderWidth: 1, borderColor: "#263652" },
  chipSelected: { backgroundColor: "#6d8cff", borderColor: "#9aafff" },
  chipText: { color: "#b8c4dd", fontWeight: "700", fontSize: 12 },
  chipTextSelected: { color: "#061024" },
  settingRow: { flexDirection: "row", justifyContent: "space-between", alignItems: "flex-end", gap: 10 },
  settingCopy: { flex: 1 },
  stepper: { flexDirection: "row", alignItems: "center", backgroundColor: "#111a2b", borderRadius: 13, overflow: "hidden", borderWidth: 1, borderColor: "#263652" },
  stepperButton: { width: 33, height: 36, justifyContent: "center", alignItems: "center" },
  stepperText: { color: "#d5e0f8", fontSize: 21 },
  stepperValue: { color: "#f5f7ff", minWidth: 36, textAlign: "center", fontWeight: "800", fontSize: 13 },
  aspectRow: { flexDirection: "row", gap: 8 },
  aspect: { flex: 1, paddingVertical: 12, borderRadius: 12, backgroundColor: "#111a2b", borderWidth: 1, borderColor: "#263652", alignItems: "center" },
  aspectSelected: { backgroundColor: "#293f89", borderColor: "#8fa7ff" },
  aspectText: { color: "#b8c4dd", fontSize: 12, fontWeight: "700" },
  aspectTextSelected: { color: "#fff" },
  generateButton: { marginTop: 8, minHeight: 54, borderRadius: 17, backgroundColor: "#8ba6ff", alignItems: "center", justifyContent: "center", paddingHorizontal: 16 },
  generateDisabled: { backgroundColor: "#33425d" },
  generateText: { color: "#07101f", fontSize: 15, fontWeight: "900", textAlign: "center" },
  cancelButton: { marginTop: 8, minHeight: 54, borderRadius: 17, backgroundColor: "#41242b", borderColor: "#ff8792", borderWidth: 1, alignItems: "center", justifyContent: "center", paddingHorizontal: 16 },
  cancelText: { color: "#ffd8dc", fontSize: 15, fontWeight: "900" },
  jobStatus: { flexDirection: "row", alignItems: "center", justifyContent: "center", gap: 8, backgroundColor: "#0d1424", borderRadius: 13, padding: 12 },
  jobStatusText: { color: "#b4c2dc", fontSize: 12, fontWeight: "700" },
  scoreNote: { backgroundColor: "#111a2d", borderLeftWidth: 3, borderLeftColor: "#7a96fb", borderRadius: 10, padding: 10 },
  scoreNoteText: { color: "#aebce0", fontSize: 11, lineHeight: 16 },
  results: { gap: 10, marginTop: 4 },
  resultGrid: { flexDirection: "row", flexWrap: "wrap", gap: 10 },
  resultCard: { width: "48%", backgroundColor: "#0e1626", borderRadius: 16, overflow: "hidden", borderWidth: 1, borderColor: "#263652" },
  resultImage: { width: "100%", aspectRatio: 0.76, backgroundColor: "#111a2b" },
  resultMeta: { flexDirection: "row", alignItems: "center", justifyContent: "space-between", paddingHorizontal: 9, paddingTop: 8, gap: 4 },
  resultRank: { color: "#e9efff", fontWeight: "900", fontSize: 12 },
  resultScore: { color: "#93a9e8", fontSize: 10, fontWeight: "700", flexShrink: 1, textAlign: "right" },
  seedText: { color: "#75839d", fontSize: 9, paddingHorizontal: 9, paddingTop: 3, paddingBottom: 9 },
  resultCaption: { color: "#8c9cb8", fontSize: 9, lineHeight: 13, paddingHorizontal: 9, paddingBottom: 9, marginTop: -4 },
  dimmed: { opacity: 0.55 },
});
