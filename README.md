# KiwanMiniNN (Raqia Kiwan)

A small neural network library implemented from scratch using NumPy (no Keras/PyTorch/TensorFlow).

## Structure
- `KiwanMiniNN/layers`: basic layers (Affine, ReLU, Sigmoid, BatchNorm, Dropout)
- `KiwanMiniNN/losses`: softmax + cross entropy
- `KiwanMiniNN/optimizers`: SGD (+ Momentum/AdaGrad/Adam if needed)
- `KiwanMiniNN/models`: `KiwanMiniNN` model
- `KiwanMiniNN/training`: `Trainer`
- `KiwanMiniNN/tuning`: `HyperparameterTuning`

## Run example (Iris)
```bash
pip install -r requirements.txt
python -m KiwanMiniNN.examples.test_iris
```

(Or run `examples/test_iris.py` directly.)


## ملاحظات حول التنفيذ

في هذا المشروع تم بناء شبكة عصبية من الصفر باستخدام NumPy فقط، بدون
الاعتماد على مكتبات جاهزة، وذلك بهدف فهم آلية عمل الشبكة العصبية بشكل
عملي من الداخل.

تم تقسيم الكود على شكل وحدات (modules) ومجلدات لتنظيم العمل وجعله
أوضح وأسهل للتوسعة لاحقاً، حيث أن جميع الطبقات ترث من طبقة أساسية مجردة،
مما ساعد على تطبيق مبدأ البرمجة كائنية التوجه وتنظيم عمليتي الـ forward
والـ backward.

جرّبت أكثر من طريقة لتهيئة الأوزان، ولاحظت أن طريقة He كانت أنسب مع
دالة ReLU، بينما طريقة Xavier أعطت نتائج أفضل مع Sigmoid، لذلك تم
اختيار طريقة التهيئة بناءً على نوع دالة التفعيل.

كما تم تطبيق Hyperparameter Tuning لتجربة أكثر من قيمة لمعامل التعلم
(learning rate) وحجم الدفعة (batch size)، ومقارنة النتائج لاختيار
الإعداد الأفضل.

أثناء التدريب كان من المهم تحديد عدد الإيبوكس بشكل مناسب، لأن زيادة عدد
الإيبوكس قد تؤدي إلى مشكلة الأوفر فيتنغ، حيث تبدأ الشبكة بحفظ البيانات
(تبصم بصم) بدلاً من التعميم، مما يؤثر على الأداء عند اختبار النموذج
على بيانات جديدة.


## نتائج التجارب

بعد تنفيذ Hyperparameter Tuning، تبيّن أن أفضل إعداد كان عند استخدام
learning rate بقيمة 0.1، وحجم دفعة (batch size) يساوي 16، مع دالة
التفعيل ReLU.

هذا الإعداد أعطى دقة (اكيروسي) وصلت تقريباً إلى 90% على بيانات الاختبار،
وكان أداؤه أفضل من باقي الإعدادات التي تم تجربتها.

