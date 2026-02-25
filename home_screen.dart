// lib/screens/home_screen.dart

import 'dart:io';
import 'package:flutter/material.dart';
import 'package:flutter_animate/flutter_animate.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:image_picker/image_picker.dart';
import '../services/prediction_service.dart';
import '../widgets/result_card.dart';

/// Jetson API URL — cihazınızın yerel IP'siyle değiştirin
const String kApiBaseUrl = 'http://192.168.1.50:8000';

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  final _picker  = ImagePicker();
  final _service = const PredictionService(baseUrl: kApiBaseUrl);

  File?              _selectedImage;
  PredictionResult?  _result;
  bool               _isLoading = false;
  String?            _error;

  // ─── Görüntü Seçimi ────────────────────────────────────────────────────────
  Future<void> _pickImage(ImageSource source) async {
    try {
      final XFile? picked = await _picker.pickImage(
        source: source,
        imageQuality: 90,
        maxWidth: 1024,
        maxHeight: 1024,
      );
      if (picked == null) return;

      setState(() {
        _selectedImage = File(picked.path);
        _result  = null;
        _error   = null;
      });

      await _analyze();
    } catch (e) {
      _setError('Görüntü seçilemedi: $e');
    }
  }

  // ─── Analiz ────────────────────────────────────────────────────────────────
  Future<void> _analyze() async {
    if (_selectedImage == null) return;

    setState(() {
      _isLoading = true;
      _error     = null;
      _result    = null;
    });

    try {
      final result = await _service.predict(_selectedImage!);
      setState(() {
        _result    = result;
        _isLoading = false;
      });
    } on PredictionException catch (e) {
      _setError(e.message);
    } catch (e) {
      _setError('Beklenmeyen hata: $e');
    }
  }

  void _setError(String msg) {
    setState(() {
      _error     = msg;
      _isLoading = false;
    });
  }

  // ─── UI ─────────────────────────────────────────────────────────────────────
  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFFF8F9FA),
      appBar: _buildAppBar(),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              _buildImagePreview(),
              const SizedBox(height: 20),
              _buildActionButtons(),
              const SizedBox(height: 24),
              if (_isLoading)   _buildLoadingState(),
              if (_error != null)  _buildErrorBanner(),
              if (_result != null) ResultCard(result: _result!),
              const SizedBox(height: 40),
              _buildDisclaimer(),
            ],
          ),
        ),
      ),
    );
  }

  AppBar _buildAppBar() {
    return AppBar(
      backgroundColor: Colors.white,
      elevation: 0,
      centerTitle: false,
      title: Row(
        children: [
          Container(
            padding: const EdgeInsets.all(8),
            decoration: BoxDecoration(
              color: const Color(0xFF1A237E).withOpacity(0.1),
              borderRadius: BorderRadius.circular(12),
            ),
            child: const Icon(Icons.biotech_rounded, color: Color(0xFF1A237E), size: 22),
          ),
          const SizedBox(width: 12),
          Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                'MelanomAI',
                style: GoogleFonts.inter(
                  fontSize: 18,
                  fontWeight: FontWeight.w800,
                  color: const Color(0xFF1A237E),
                ),
              ),
              Text(
                'Deri Lezyonu Analizi',
                style: GoogleFonts.inter(
                  fontSize: 11,
                  color: Colors.grey[500],
                  fontWeight: FontWeight.w400,
                ),
              ),
            ],
          ),
        ],
      ),
      actions: [
        // Bağlantı durumu ikonu
        _ConnectionStatusButton(service: _service),
        const SizedBox(width: 8),
      ],
    );
  }

  Widget _buildImagePreview() {
    return GestureDetector(
      onTap: () => _showSourcePicker(),
      child: Container(
        height: 260,
        decoration: BoxDecoration(
          color: Colors.white,
          borderRadius: BorderRadius.circular(24),
          border: Border.all(
            color: _selectedImage != null
                ? const Color(0xFF1A237E).withOpacity(0.3)
                : Colors.grey.shade200,
            width: 2,
          ),
          boxShadow: [
            BoxShadow(
              color: Colors.black.withOpacity(0.06),
              blurRadius: 20,
              offset: const Offset(0, 4),
            ),
          ],
        ),
        clipBehavior: Clip.antiAlias,
        child: _selectedImage != null
            ? Stack(
                fit: StackFit.expand,
                children: [
                  Image.file(_selectedImage!, fit: BoxFit.cover),
                  Positioned(
                    top: 12,
                    right: 12,
                    child: GestureDetector(
                      onTap: () => setState(() {
                        _selectedImage = null;
                        _result = null;
                        _error  = null;
                      }),
                      child: Container(
                        padding: const EdgeInsets.all(6),
                        decoration: BoxDecoration(
                          color: Colors.black54,
                          borderRadius: BorderRadius.circular(8),
                        ),
                        child: const Icon(Icons.close, color: Colors.white, size: 18),
                      ),
                    ),
                  ),
                ],
              )
            : _buildEmptyImagePlaceholder(),
      ),
    ).animate().fadeIn().scale(begin: const Offset(0.97, 0.97));
  }

  Widget _buildEmptyImagePlaceholder() {
    return Column(
      mainAxisAlignment: MainAxisAlignment.center,
      children: [
        Icon(Icons.add_photo_alternate_outlined,
            size: 56, color: Colors.grey[400]),
        const SizedBox(height: 12),
        Text(
          'Görüntü Seçin veya Çekin',
          style: GoogleFonts.inter(
            fontSize: 15,
            fontWeight: FontWeight.w600,
            color: Colors.grey[600],
          ),
        ),
        const SizedBox(height: 4),
        Text(
          'Analiz edilecek cilt lezyonu fotoğrafı',
          style: GoogleFonts.inter(fontSize: 12, color: Colors.grey[400]),
        ),
      ],
    );
  }

  Widget _buildActionButtons() {
    return Row(
      children: [
        Expanded(
          child: _ActionButton(
            icon: Icons.photo_library_outlined,
            label: 'Galeri',
            onTap: () => _pickImage(ImageSource.gallery),
            color: const Color(0xFF1565C0),
          ),
        ),
        const SizedBox(width: 12),
        Expanded(
          child: _ActionButton(
            icon: Icons.camera_alt_outlined,
            label: 'Kamera',
            onTap: () => _pickImage(ImageSource.camera),
            color: const Color(0xFF1B5E20),
          ),
        ),
        if (_selectedImage != null && _result == null && !_isLoading) ...[
          const SizedBox(width: 12),
          Expanded(
            child: _ActionButton(
              icon: Icons.analytics_outlined,
              label: 'Analiz Et',
              onTap: _analyze,
              color: const Color(0xFF4A148C),
            ),
          ),
        ],
      ],
    );
  }

  Widget _buildLoadingState() {
    return Container(
      padding: const EdgeInsets.all(32),
      margin: const EdgeInsets.only(bottom: 20),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(24),
      ),
      child: Column(
        children: [
          const CircularProgressIndicator(color: Color(0xFF1A237E)),
          const SizedBox(height: 16),
          Text(
            'TensorRT ile analiz ediliyor...',
            style: GoogleFonts.inter(
              fontSize: 14,
              color: Colors.grey[600],
              fontWeight: FontWeight.w500,
            ),
          ),
          const SizedBox(height: 4),
          Text(
            'Jetson Orin Nano FP16',
            style: GoogleFonts.inter(fontSize: 12, color: Colors.grey[400]),
          ),
        ],
      ),
    ).animate().fadeIn().shimmer(duration: 1200.ms);
  }

  Widget _buildErrorBanner() {
    return Container(
      margin: const EdgeInsets.only(bottom: 16),
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: Colors.red.shade50,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: Colors.red.shade200),
      ),
      child: Row(
        children: [
          Icon(Icons.error_outline, color: Colors.red[700], size: 22),
          const SizedBox(width: 12),
          Expanded(
            child: Text(
              _error!,
              style: GoogleFonts.inter(
                fontSize: 13,
                color: Colors.red[700],
                fontWeight: FontWeight.w500,
              ),
            ),
          ),
        ],
      ),
    ).animate().fadeIn().slideY(begin: -0.1);
  }

  Widget _buildDisclaimer() {
    return Container(
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: Colors.amber.shade50,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: Colors.amber.shade200),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(Icons.info_outline, color: Colors.amber[800], size: 18),
          const SizedBox(width: 10),
          Expanded(
            child: Text(
              'Bu uygulama tanı koymaz. Sonuçlar yalnızca bilgilendirme amaçlıdır. '
              'Lütfen sağlık sorunları için bir dermatologa danışın.',
              style: GoogleFonts.inter(
                fontSize: 12,
                color: Colors.amber[900],
                height: 1.5,
              ),
            ),
          ),
        ],
      ),
    );
  }

  void _showSourcePicker() {
    showModalBottomSheet(
      context: context,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(20)),
      ),
      builder: (_) => SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(20),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              ListTile(
                leading: const Icon(Icons.photo_library),
                title: Text('Galeriden Seç', style: GoogleFonts.inter()),
                onTap: () { Navigator.pop(context); _pickImage(ImageSource.gallery); },
              ),
              ListTile(
                leading: const Icon(Icons.camera_alt),
                title: Text('Kamerayı Kullan', style: GoogleFonts.inter()),
                onTap: () { Navigator.pop(context); _pickImage(ImageSource.camera); },
              ),
            ],
          ),
        ),
      ),
    );
  }
}

// ─── Küçük Bileşenler ──────────────────────────────────────────────────────────
class _ActionButton extends StatelessWidget {
  final IconData icon;
  final String label;
  final VoidCallback onTap;
  final Color color;

  const _ActionButton({
    required this.icon,
    required this.label,
    required this.onTap,
    required this.color,
  });

  @override
  Widget build(BuildContext context) {
    return Material(
      color: color,
      borderRadius: BorderRadius.circular(14),
      child: InkWell(
        borderRadius: BorderRadius.circular(14),
        onTap: onTap,
        child: Padding(
          padding: const EdgeInsets.symmetric(vertical: 14),
          child: Column(
            children: [
              Icon(icon, color: Colors.white, size: 22),
              const SizedBox(height: 4),
              Text(
                label,
                style: GoogleFonts.inter(
                  color: Colors.white,
                  fontSize: 12,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _ConnectionStatusButton extends StatefulWidget {
  final PredictionService service;
  const _ConnectionStatusButton({required this.service});

  @override
  State<_ConnectionStatusButton> createState() => _ConnectionStatusButtonState();
}

class _ConnectionStatusButtonState extends State<_ConnectionStatusButton> {
  bool? _isReachable;

  @override
  void initState() {
    super.initState();
    _check();
  }

  Future<void> _check() async {
    final ok = await widget.service.isServerReachable();
    if (mounted) setState(() => _isReachable = ok);
  }

  @override
  Widget build(BuildContext context) {
    final color = _isReachable == null
        ? Colors.grey
        : _isReachable!
            ? Colors.green
            : Colors.red;

    return IconButton(
      onPressed: _check,
      icon: Icon(Icons.circle, color: color, size: 14),
      tooltip: _isReachable == null
          ? 'Kontrol ediliyor...'
          : _isReachable!
              ? 'Jetson bağlı'
              : 'Jetson bağlı değil',
    );
  }
}
